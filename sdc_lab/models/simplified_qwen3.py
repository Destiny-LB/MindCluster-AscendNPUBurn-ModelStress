"""Single BF16 MoE decoder with fixed upstream gradient and explicit GMM backward."""
import importlib

LENGTHS = (128, 512, 2048, 4096)
SMOKE_LENGTH = 512
FWD = 'Q K proj router gmm1 expert combine out'.split()
BWD = 'dx d_norm1 d_Q d_K d_V d_norm2 d_router d_gmm1'.split()
DW = 'dWqkv dWo dWr dW1 dW2'.split()
KEYS = FWD + BWD + DW
H, E, D, I = 2048, 128, 128, 768
REQUIRED = ('npu_grouped_matmul', 'npu_fusion_attention', 'npu_moe_token_permute',
            'npu_moe_compute_expert_tokens', 'npu_moe_token_unpermute')


def setup(index):
    global torch, tn, device, bf, GMM
    torch = importlib.import_module('torch')
    tn = importlib.import_module('torch_npu')
    if not torch.npu.is_available() or not 0 <= index < torch.npu.device_count():
        raise RuntimeError('No accessible NPU at container logical index %d' % index)
    torch.npu.set_device(index)
    torch.use_deterministic_algorithms(True)
    device = 'npu:%d' % index
    bf = torch.bfloat16

    def gm(x, w, groups, kind=0):
        return tn.npu_grouped_matmul([x], [w], group_list=groups, split_item=3,
                                    group_type=kind, group_list_type=0)[0]

    class GroupedMM(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, w, groups):
            ctx.save_for_backward(x, w, groups)
            return gm(x, w, groups)

        @staticmethod
        def backward(ctx, dy):
            x, w, groups = ctx.saved_tensors
            dy = dy.contiguous()
            return gm(dy, w.transpose(1, 2), groups), gm(x.T, dy, groups, 2), None

    GMM = GroupedMM
    missing = [name for name in REQUIRED if not hasattr(tn, name)]
    return dict(device_name=torch.npu.get_device_name(index), torch=torch.__version__,
                torch_npu=getattr(tn, '__version__', 'unknown'),
                visible_count=torch.npu.device_count(), missing_ops=missing)


def norm(t):
    a = t.float()
    return (a * (a.square().mean(dim=-1, keepdim=True) + 1e-6).rsqrt()).to(bf)


class Model:
    def __init__(self, tokens, seed):
        self.tokens = tokens
        torch.manual_seed(seed)
        torch.npu.manual_seed(seed)

        def rand(*shape):
            return (torch.randn(*shape, device=device, dtype=bf) * .02).requires_grad_()

        self.weights = (rand(H, 5120), rand(4096, H), rand(H, E),
                        rand(E, H, I * 2), rand(E, I, H))
        self.x = torch.randn(tokens, H, device=device, dtype=bf, requires_grad=True)
        self.dy = torch.randn_like(self.x)
        f = torch.arange(tokens).float()[:, None] * (1000000. ** (-torch.arange(0, D, 2).float() / D))
        f = torch.cat([f, f], -1)
        self.cos = f.cos().to(device, bf)
        self.sin = f.sin().to(device, bf)
        self.mask = torch.ones(tokens, tokens, dtype=torch.bool).triu(1).to(device)

    def rope(self, t):
        left, right = t.chunk(2, -1)
        return t * self.cos + torch.cat([-right, left], -1) * self.sin

    def run(self):
        t = self.tokens
        wqkv, wo, wr, w1, w2 = self.weights
        results = {}

        def capture(name, tensor):
            if name in FWD:
                results[name] = tensor.detach()
            key = 'd_' + name
            if key in BWD:
                def save(grad):
                    results[key] = grad.detach()
                tensor.register_hook(save)
            return tensor

        qkv = capture('norm1', norm(self.x)) @ wqkv
        q, k, v = [capture(name, z).reshape(1, t, -1, D).transpose(1, 2).contiguous()
                   for name, z in zip(('Q', 'K', 'V'), qkv.split([4096, 512, 512], -1))]
        q, k = self.rope(norm(q)), self.rope(norm(k))
        attn = tn.npu_fusion_attention(q, k, v, 32, 'BNSD', atten_mask=self.mask,
                                       scale=D ** -.5, keep_prob=1., next_tockens=0)[0]
        h = self.x + capture('proj', attn.transpose(1, 2).reshape(t, 4096) @ wo)
        u = capture('norm2', norm(h))
        logits = capture('router', u @ wr)
        p, ids = logits.float().softmax(-1).topk(8)
        p = (p / p.sum(-1, keepdim=True)).to(bf)
        z, idx = tn.npu_moe_token_permute(u, ids.int())
        ordered = ids.flatten().sort().values.int()
        groups = tn.npu_moe_compute_expert_tokens(ordered, E).long()
        gate, up = capture('gmm1', GMM.apply(z, w1, groups)).chunk(2, -1)
        expert = capture('expert', GMM.apply(torch.nn.functional.silu(gate) * up, w2, groups))
        y = capture('combine', tn.npu_moe_token_unpermute(expert, idx, probs=p))
        out = capture('out', h + y)
        grads = torch.autograd.grad(out, (self.x,) + self.weights, self.dy)
        results.update(zip(['dx'] + DW, grads))
        if results.keys() != set(KEYS):
            raise RuntimeError('Missing checkpoints %s' % (set(KEYS) - results.keys()))
        return results
