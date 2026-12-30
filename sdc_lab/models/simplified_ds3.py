"""Single BF16 DeepSeek-V3-style MoE block. Expanded MLA, no cache or optimizer."""
from . import _mla
from ._common import Checkpoints
from ._moe import init_moe, resize_experts

LENGTHS = (128, 512, 2048, 4096)
SMOKE_LENGTH = 512
H, HEADS = 2048, 16
Q_RANK, KV_RANK = 1536, 512
NOPE, ROPE, VALUE = 128, 64, 128
QK = NOPE + ROPE
EXPERTS, WIDTH, TOP_K = 256, 512, 8
GROUPS, ACTIVE_GROUPS = _mla.GROUPS, _mla.ACTIVE_GROUPS
ROUTE_SCALE = _mla.ROUTE_SCALE
PARAMETERS = {'experts': (EXPERTS, (64, 128, 256)), 'topk': (TOP_K, (2, 4, 8)),
              'expert_width': (WIDTH, range(WIDTH - 2, WIDTH + 3))}

FWD = ('q_latent kv_latent Q K V proj router router_scores ids prob gmm1 swiglu expert '
       'combine shared out').split()
BWD = ('dx d_norm1 d_norm1_input_fp32 d_norm1_input d_q_latent d_kv_latent d_Q d_K d_V '
       'd_norm2 d_norm2_input d_router d_prob d_gmm1 d_swiglu d_expert d_shared_gate').split()
DW = 'dWqa dWqb dWkva dWkvb dWo dWr dW1 dW2 dWs1 dWs2'.split()
INPUTS = ('x', 'dy', 'cos', 'sin', 'mask', 'bias')
FP32 = ('router_scores', 'd_norm1_input_fp32')
KEYS = FWD + BWD + DW


def setup(index):
    global torch, tn, device, bf, GMM
    torch, tn, device, bf, GMM, env = init_moe(index)
    return env


def route(logits, bias, topk=TOP_K, *, capture=None):
    return _mla.route(logits, bias, topk, capture=capture)


class Model:
    def __init__(self, tokens, seed, *, experts=EXPERTS, topk=TOP_K, expert_width=WIDTH):
        self.num_experts, self.topk = experts, topk
        self.tokens = tokens
        torch.manual_seed(seed)
        torch.npu.manual_seed(seed)

        def rand(*shape):
            return (torch.randn(*shape, device=device, dtype=bf) * .02).requires_grad_()

        self.weights = (
            rand(H, Q_RANK), rand(Q_RANK, HEADS * QK),
            rand(H, KV_RANK + ROPE), rand(KV_RANK, HEADS * (NOPE + VALUE)),
            rand(HEADS * VALUE, H), rand(H, experts),
            rand(experts, H, 2 * WIDTH), rand(experts, WIDTH, H),
            rand(H, 2 * WIDTH), rand(WIDTH, H),
        )
        self.x = torch.randn(tokens, H, device=device, dtype=bf, requires_grad=True)
        self.dy = torch.randn_like(self.x)
        # Fixed synthetic correction bias. No dynamic load-balancing updates.
        self.bias = torch.randn(experts, device=device) * .01
        angles = torch.arange(tokens).float()[:, None] * (10000. ** (-torch.arange(0, ROPE, 2).float() / ROPE))
        self.cos = angles.cos().to(device, bf)
        self.sin = angles.sin().to(device, bf)
        self.mask = torch.ones(tokens, tokens, dtype=torch.bool).triu(1).to(device)

        if expert_width != WIDTH:
            i = DW.index('dW1')
            routed = resize_experts(torch, self.weights[i], self.weights[i + 1], expert_width)
            self.weights = self.weights[:i] + routed + self.weights[i + 2:]

    def rope(self, x):
        return _mla.rotate_pairs(x, self.cos, self.sin)

    def attention(self, x, capture):
        return _mla.attention(x, self.weights[:5], capture, HEADS, self.cos, self.sin, self.mask, tn)

    def experts(self, u, capture):
        return _mla.experts(u, self.weights[5:], capture, self.bias, self.topk, tn, GMM)

    def run(self):
        capture = Checkpoints(FWD, BWD)

        h = self.x + self.attention(capture.norm1(self.x, bf), capture)
        y = self.experts(capture.norm2(h, bf), capture)
        out = capture('out', h + y)
        return capture.finish(torch, out, self.dy, self.x, self.weights, DW)
