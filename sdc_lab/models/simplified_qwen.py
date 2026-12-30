"""Single BF16 MoE decoder with fixed upstream gradient and explicit GMM backward."""
from ._common import Checkpoints, rms_norm
from ._moe import init_moe, resize_experts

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

    def run(self):
        t = self.tokens
        wqkv, wo, wr, w1, w2 = self.weights
        capture = Checkpoints(FWD, BWD)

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
        gate, up = capture('gmm1', GMM.apply(z, w1, groups)).chunk(2, -1)
        act = capture('swiglu', capture.swiglu(gate, up))
        expert = capture('expert', GMM.apply(act, w2, groups))
        y = capture('combine', tn.npu_moe_token_unpermute(expert, idx, probs=p))
        out = capture('out', h + y)
        return capture.finish(torch, out, self.dy, self.x, self.weights, DW)
