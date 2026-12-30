"""Dense BF16 decoder. Full multi-head attention and an ungrouped SwiGLU FFN."""
from ._common import Checkpoints, init_npu

LENGTHS = (128, 512, 2048, 4096)
EXTRA_LENGTHS = (127, 129, 511, 513, 2047, 2049)
SMOKE_LENGTH = 512
H, HEADS, D, WIDTH = 2048, 16, 128, 6144
PARAMETERS = {'ffn_width': (WIDTH, range(6142, 6147))}
FWD = 'Q Q_rope K V attention proj gate_up swiglu down out'.split()
BWD = ('dx d_norm1 d_norm1_input_fp32 d_norm1_input d_Q d_K d_V d_attention '
       'd_norm2 d_norm2_input_fp32 d_norm2_input d_silu d_gate_up d_swiglu').split()
DW = 'dWqkv dWo dWgate_up dWdown'.split()
INPUTS = ('x', 'dy', 'cos', 'sin', 'mask')
FP32 = ('d_norm1_input_fp32', 'd_norm2_input_fp32')
KEYS = FWD + BWD + DW
REQUIRED = ('npu_fusion_attention',)


def setup(index):
    global torch, tn, device, bf
    torch, tn, device, bf, env = init_npu(index, REQUIRED)
    return env


class Model:
    def __init__(self, tokens, seed, *, ffn_width=WIDTH):
        self.tokens = tokens
        torch.manual_seed(seed)
        torch.npu.manual_seed(seed)

        def rand(*shape):
            return (torch.randn(*shape, device=device, dtype=bf) * .02).requires_grad_()

        self.weights = (rand(H, 3 * H), rand(H, H), rand(H, 2 * ffn_width), rand(ffn_width, H))
        self.x = torch.randn(tokens, H, device=device, dtype=bf, requires_grad=True)
        self.dy = torch.randn_like(self.x)
        angles = torch.arange(tokens).float()[:, None] * (10000. ** (-torch.arange(0, D, 2).float() / D))
        angles = torch.cat((angles, angles), dim=-1)
        self.cos = angles.cos().to(device, bf)
        self.sin = angles.sin().to(device, bf)
        self.mask = torch.ones(tokens, tokens, dtype=torch.bool).triu(1).to(device)

    def rope(self, t):
        left, right = t.chunk(2, -1)
        return t * self.cos + torch.cat((-right, left), dim=-1) * self.sin

    def run(self):
        capture = Checkpoints(FWD, BWD)
        wqkv, wo, gate_up, down = self.weights
        qkv = capture.norm1(self.x, bf) @ wqkv
        q, k, v = [capture(name, part).reshape(1, self.tokens, HEADS, D).transpose(1, 2).contiguous()
                   for name, part in zip(('Q', 'K', 'V'), qkv.chunk(3, -1))]
        q = capture('Q_rope', self.rope(q))
        ctx = tn.npu_fusion_attention(q, self.rope(k), v, HEADS, 'BNSD',
                                      atten_mask=self.mask, scale=D ** -.5,
                                      keep_prob=1., next_tockens=0)[0]
        attn = capture('attention', ctx.transpose(1, 2).reshape(self.tokens, H))
        h = self.x + capture('proj', attn @ wo)
        u = capture.norm2(h, bf)
        gate, up = capture('gate_up', u @ gate_up).chunk(2, -1)
        z = capture('swiglu', capture.swiglu(gate, up))
        out = capture('out', h + capture('down', z @ down))
        return capture.finish(torch, out, self.dy, self.x, self.weights, DW)
