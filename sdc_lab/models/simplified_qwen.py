"""Single BF16 MoE decoder with fixed upstream gradient and explicit GMM backward."""
from ._common import Checkpoints, rms_norm
from ._moe import grouped_matmul, init_moe, resize_experts

LENGTHS = (128, 512, 2048, 4096)
EXTRA_LENGTHS = (1856, 2176)
SMOKE_LENGTH = 512
FWD = 'Q Q_rope K proj router router_scores gmm1 expert combine out'.split()
BWD = ('dx d_norm1 d_norm1_input_fp32 d_norm1_input d_Q d_K d_V '
       'd_norm2 d_norm2_input_fp32 d_norm2_input d_silu d_router d_prob d_gmm1 d_swiglu').split()
DW = 'dWqkv dWo dWr dW1 dW2'.split()
INPUTS = ('x', 'dy', 'cos', 'sin', 'mask')
FP32 = ('router_scores', 'd_norm1_input_fp32', 'd_norm2_input_fp32')
KEYS = FWD + BWD + DW
H, E, D, I = 2048, 128, 128, 768
TOP_K = 8
PARAMETERS = {'experts': (E, (64, 128, 256)), 'topk': (TOP_K, (2, 4, 8)),
              'expert_width': (I, range(I - 2, I + 3))}


def setup(index):
    global torch, tn, device, bf, GMM
    torch, tn, device, bf, GMM, env = init_moe(index)
    return env


def norm(t):
    return rms_norm(t, bf)


class Model:
    def __init__(self, tokens, seed, *, experts=E, topk=TOP_K, expert_width=I):
        self.num_experts, self.topk = experts, topk
        self.tokens = tokens
        torch.manual_seed(seed)
        torch.npu.manual_seed(seed)

        def rand(*shape):
            return (torch.randn(*shape, device=device, dtype=bf) * .02).requires_grad_()

        self.weights = (rand(H, 5120), rand(4096, H), rand(H, experts),
                        rand(experts, H, I * 2), rand(experts, I, H))
        self.x = torch.randn(tokens, H, device=device, dtype=bf, requires_grad=True)
        self.dy = torch.randn_like(self.x)
        f = torch.arange(tokens).float()[:, None] * (1000000. ** (-torch.arange(0, D, 2).float() / D))
        f = torch.cat([f, f], -1)
        self.cos = f.cos().to(device, bf)
        self.sin = f.sin().to(device, bf)
        self.mask = torch.ones(tokens, tokens, dtype=torch.bool).triu(1).to(device)

        if expert_width != I:
            i = DW.index('dW1')
            routed = resize_experts(torch, self.weights[i], self.weights[i + 1], expert_width)
            self.weights = self.weights[:i] + routed + self.weights[i + 2:]

    def rope(self, t):
        left, right = t.chunk(2, -1)
        return t * self.cos + torch.cat([-right, left], -1) * self.sin

    def dispatch(self, capture):
        t = self.tokens
        wqkv, wo, wr = self.weights[:3]

        qkv = capture.norm1(self.x, bf) @ wqkv
        q, k, v = [capture(name, z).reshape(1, t, -1, D).transpose(1, 2).contiguous()
                   for name, z in zip(('Q', 'K', 'V'), qkv.split([4096, 512, 512], -1))]
        q, k = capture('Q_rope', self.rope(norm(q))), self.rope(norm(k))
        attn = tn.npu_fusion_attention(q, k, v, 32, 'BNSD', atten_mask=self.mask,
                                       scale=D ** -.5, keep_prob=1., next_tockens=0)[0]
        h = self.x + capture('proj', attn.transpose(1, 2).reshape(t, 4096) @ wo)
        u = capture.norm2(h, bf)
        logits = capture('router', u @ wr)
        scores = capture('router_scores', logits.float().softmax(-1))
        p, ids = scores.topk(self.topk)
        p = capture('prob', (p / p.sum(-1, keepdim=True)).to(bf))
        z, idx = tn.npu_moe_token_permute(u, ids.int())
        ordered = ids.flatten().sort().values.int()
        groups = tn.npu_moe_compute_expert_tokens(ordered, self.num_experts).long()
        return z, groups, h, idx, p

    @staticmethod
    def combine(capture, raw, w2, groups, h, idx, p):
        gate, up = capture('gmm1', raw).chunk(2, -1)
        act = capture('swiglu', capture.swiglu(gate, up))
        expert = capture('expert', GMM.apply(act, w2, groups))
        y = capture('combine', tn.npu_moe_token_unpermute(expert, idx, probs=p))
        return capture('out', h + y)

    def run(self):
        capture = Checkpoints(FWD, BWD)
        z, groups, h, idx, p = self.dispatch(capture)
        w1, w2 = self.weights[-2:]
        out = self.combine(capture, GMM.apply(z, w1, groups), w2, groups, h, idx, p)
        return capture.finish(torch, out, self.dy, self.x, self.weights, DW)


class _GMMWindow:
    """Share dispatch within a window, then differentiate each expert output separately."""

    def __init__(self, tokens, seed, *, path, experts, topk, expert_width, window):
        self.block = Model(tokens, seed, experts=experts, topk=topk, expert_width=expert_width)
        self.window = window
        self.weight_grad = path == 'gmm_dw'
        for key in INPUTS:
            setattr(self, key, getattr(self.block, key))
        self.wqkv, self.wo, self.wr, self.w1, self.w2 = (w.detach() for w in self.block.weights)
        self.weights = (self.w1,) if self.weight_grad else ()

    def _dispatch(self):
        with torch.no_grad():
            return self.block.dispatch(Checkpoints([], []))

    def _backward(self, raw, context, target=None):
        out = self.block.combine(Checkpoints([], []), raw, self.w2, *context)
        targets = (raw,) if target is None else (raw, target)
        grads = torch.autograd.grad(out, targets, self.dy)
        row = dict(gmm1=raw.detach(), out=out.detach(), d_gmm1=grads[0].contiguous())
        if target is not None:
            row['dW1' if self.weight_grad else 'd_permuted'] = grads[1]
        return row

    def run(self):
        # Single-step reference through the same autograd function as the Block.
        z, groups, h, idx, p = self._dispatch()
        weight = self.w1.detach()
        target = (weight if self.weight_grad else z).requires_grad_()
        raw = GMM.apply(z, weight, groups)
        return self._backward(raw, (groups, h, idx, p), target)

    def run_window(self):
        z, groups, h, idx, p = self._dispatch()
        rows = []
        for _ in range(self.window):
            raw = grouped_matmul(tn, z, self.w1, groups).requires_grad_()
            rows.append(self._backward(raw, (groups, h, idx, p)))
        # Keep the target GMM calls consecutive. No upstream gradient is reused.
        if self.weight_grad:
            xt = z.T
            for row in rows:
                row['dW1'] = grouped_matmul(tn, xt, row['d_gmm1'], groups, 2)
        else:
            wt = self.w1.transpose(1, 2)
            for row in rows:
                row['d_permuted'] = grouped_matmul(tn, row['d_gmm1'], wt, groups)
        for i in range(self.window):
            yield rows[i]
            rows[i] = None


class _GMMPath:
    setup = staticmethod(setup)
    Model = _GMMWindow

    def __init__(self, path, tokens, experts):
        self.LENGTHS = (tokens,)
        self.EXTRA_LENGTHS = tuple(t for t in LENGTHS if t != tokens)
        self.SMOKE_LENGTH = tokens
        self.PARAMETERS = {
            'path': (path, (path,)),
            'experts': (experts, (16, 32, 64, 128)),
            'topk': PARAMETERS['topk'],
            'expert_width': (I, (I,)),
            'window': (64, (1, 8, 16, 32, 64)),
        }
        self.INPUTS = (*INPUTS, 'wqkv', 'wo', 'wr', 'w2')
        self.DW = ['dW1'] if path == 'gmm_dw' else []
        if not self.DW:
            self.INPUTS += ('w1',)
        self.KEYS = ['gmm1', 'out', 'd_gmm1', 'dW1' if self.DW else 'd_permuted']

    def validate(self, tokens, params):
        routed = tokens * params['topk']
        width = 2 * params['expert_width']
        target = params['experts'] * H * width if self.DW else routed * H
        elements = 2 * routed * width + tokens * H + target
        # BF16 outputs only. Reserve additional space for weights and temporary tensors.
        if 2 * params['window'] * elements > 14 * 1024**3:
            raise ValueError('GMM window outputs exceed 14 GiB, reduce --window')


PATHS = {'gmm_dx': _GMMPath('gmm_dx', 512, 128),
         'gmm_dw': _GMMPath('gmm_dw', 2048, 16)}
