"""Dense BF16 decoder. Fused MHA/MQA or explicit MHA with an ungrouped SwiGLU FFN."""
from . import _dense_ffn
from ._common import Checkpoints, init_npu, rms_norm_fp32

PATHS = {'ffn': _dense_ffn}
LENGTHS = (128, 512, 2048, 4096)
EXTRA_LENGTHS = (127, 129, 511, 513, 2047, 2049)
SMOKE_LENGTH = 512
H, HEADS, D, WIDTH = 2048, 16, 128, 6144
PARAMETERS = {
    'ffn_width': (WIDTH, range(6142, 6147)),
    'attention': ('mha', ('mha', 'mqa', 'explicit')),
    'norm': ('rmsnorm', ('rmsnorm', 'layernorm')),
}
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


def layer_norm_fp32(a):
    return torch.nn.functional.layer_norm(a, (H,), eps=1e-6)


class Model:
    def __init__(self, tokens, seed, *, ffn_width=WIDTH, attention='mha', norm='rmsnorm'):
        if attention not in PARAMETERS['attention'][1] or norm not in PARAMETERS['norm'][1]:
            raise ValueError('Invalid Dense attention or normalization')
        self.tokens = tokens
        self.attention = attention
        self.normalize = layer_norm_fp32 if norm == 'layernorm' else rms_norm_fp32
        torch.manual_seed(seed)
        torch.npu.manual_seed(seed)

        def rand(*shape):
            return (torch.randn(*shape, device=device, dtype=bf) * .02).requires_grad_()

        self.weights = (rand(H, 3 * H), rand(H, H), rand(H, 2 * ffn_width), rand(ffn_width, H))
        if attention == 'mqa':
            # Keep the same random draws for Q, the FFN, x and dy as in MHA.
            q, k, v = self.weights[0].detach().chunk(3, -1)
            wqkv = torch.cat((q, k[:, :D], v[:, :D]), -1).contiguous().requires_grad_()
            self.weights = (wqkv, *self.weights[1:])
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
        capture = Checkpoints(FWD, BWD, normalize=self.normalize)
        wqkv, wo, gate_up, down = self.weights
        qkv = capture.norm1(self.x, bf) @ wqkv
        parts = qkv.split((H, D, D), -1) if self.attention == 'mqa' else qkv.chunk(3, -1)
        q, k, v = [capture(name, part).reshape(1, self.tokens, -1, D).transpose(1, 2).contiguous()
                   for name, part in zip(('Q', 'K', 'V'), parts)]
        q = capture('Q_rope', self.rope(q))
        k = self.rope(k)
        if self.attention == 'explicit':
            logits = (q @ k.transpose(-1, -2)).float() * (D ** -.5)
            probs = logits.masked_fill(self.mask, float('-inf')).softmax(-1).to(bf)
            ctx = probs @ v
        else:
            ctx = tn.npu_fusion_attention(q, k, v, HEADS, 'BNSD', atten_mask=self.mask,
                                          scale=D ** -.5, keep_prob=1., next_tockens=0)[0]
        attn = capture('attention', ctx.transpose(1, 2).reshape(self.tokens, H))
        h = self.x + capture('proj', attn @ wo)
        u = capture.norm2(h, bf)
        gate, up = capture('gate_up', u @ gate_up).chunk(2, -1)
        z = capture('swiglu', capture.swiglu(gate, up))
        out = capture('out', h + capture('down', z @ down))
        return capture.finish(torch, out, self.dy, self.x, self.weights, DW)
