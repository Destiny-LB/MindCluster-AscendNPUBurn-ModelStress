"""Single BF16 DeepSeek-V3-style MoE block. Expanded MLA, no cache or optimizer."""
from ._common import Checkpoints, rms_norm
from ._moe import init_moe, resize_channels, resize_experts

LENGTHS = (128, 512, 2048, 4096)
EXTRA_LENGTHS = (2240, 2304)
SMOKE_LENGTH = 512
H, HEADS = 2048, 16
Q_RANK, KV_RANK = 1536, 512
NOPE, ROPE, VALUE = 128, 64, 128
QK = NOPE + ROPE
EXPERTS, WIDTH, TOP_K = 256, 512, 8
GROUPS, ACTIVE_GROUPS = 8, 4
ROUTE_SCALE = 2.5
PARAMETERS = {'experts': (EXPERTS, (64, 128, 256)), 'topk': (TOP_K, (2, 4, 8)),
              'expert_width': (WIDTH, range(WIDTH - 2, WIDTH + 3)),
              'q_rank': (Q_RANK, (Q_RANK - 1, Q_RANK)),
              'kv_rank': (KV_RANK, (KV_RANK, KV_RANK + 1)),
              'shared_width': (WIDTH, (WIDTH - 1, WIDTH))}

FWD = ('q_latent kv_latent Q K V proj router router_scores ids prob gmm1 swiglu expert '
       'combine shared out').split()
BWD = ('dx d_norm1 d_norm1_input_fp32 d_norm1_input d_q_latent d_kv_latent d_Q d_K d_V '
       'd_norm2 d_norm2_input_fp32 d_norm2_input d_silu d_router d_prob d_gmm1 d_swiglu d_expert '
       'd_shared_silu d_shared_gate').split()
DW = 'dWqa dWqb dWkva dWkvb dWo dWr dW1 dW2 dWs1 dWs2'.split()
INPUTS = ('x', 'dy', 'cos', 'sin', 'mask', 'bias')
FP32 = ('router_scores', 'd_norm1_input_fp32', 'd_norm2_input_fp32')
KEYS = FWD + BWD + DW


def setup(index):
    global torch, tn, device, bf, GMM
    torch, tn, device, bf, GMM, env = init_moe(index)
    return env


def route(logits, bias, topk=TOP_K, *, capture=None):
    """Select groups by top-two sum. Bias changes eligibility, never mixture weights."""
    scores = logits.float().sigmoid()
    if capture is not None:
        capture('router_scores', scores)
    grouped = (scores.detach() + bias).reshape(-1, GROUPS, logits.shape[-1] // GROUPS)
    quality = grouped.topk(2, dim=-1).values.sum(-1)
    chosen = quality.topk(ACTIVE_GROUPS, dim=-1).indices
    active = torch.zeros_like(quality).scatter_(1, chosen, 1.)
    candidates = grouped.masked_fill(active.unsqueeze(-1) == 0, float('-inf'))
    ids = candidates.flatten(1).topk(topk, dim=-1).indices
    values = scores.gather(1, ids)
    weights = values / values.sum(-1, keepdim=True).clamp_min(1e-20)
    return (weights * ROUTE_SCALE).to(logits.dtype), ids


class Model:
    def __init__(self, tokens, seed, *, experts=EXPERTS, topk=TOP_K, expert_width=WIDTH,
                 q_rank=Q_RANK, kv_rank=KV_RANK, shared_width=WIDTH):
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

        # Resize after all default draws to preserve x, dy, bias and unrelated weights.
        qa, qb, kva, kvb, wo, wr, w1, w2, ws1, ws2 = self.weights
        if expert_width != WIDTH:
            w1, w2 = resize_experts(torch, w1, w2, expert_width)
        if q_rank != Q_RANK or kv_rank != KV_RANK:
            with torch.no_grad():
                if q_rank != Q_RANK:
                    qa = resize_channels(torch, qa, 1, q_rank)
                    qb = resize_channels(torch, qb, 0, q_rank)
                if kv_rank != KV_RANK:
                    # The last ROPE channels are independent of the latent rank.
                    latent, rotary = kva.split((KV_RANK, ROPE), -1)
                    kva = torch.cat((resize_channels(torch, latent, 1, kv_rank), rotary), -1)
                    kvb = resize_channels(torch, kvb, 0, kv_rank)
            qa, qb, kva, kvb = (w.detach().requires_grad_() for w in (qa, qb, kva, kvb))
        if shared_width != WIDTH:
            ws1, ws2 = resize_experts(torch, ws1, ws2, shared_width)
        self.weights = (qa, qb, kva, kvb, wo, wr, w1, w2, ws1, ws2)

    def rope(self, x):
        # Adjacent real/imaginary pairs, broadcast across heads.
        a, b = x.unflatten(-1, (ROPE // 2, 2)).unbind(-1)
        return torch.stack((a * self.cos - b * self.sin, b * self.cos + a * self.sin), -1).flatten(-2)

    def attention(self, x, capture):
        qa, qb, kva, kvb, wo = self.weights[:5]
        t = self.tokens
        q_latent = capture('q_latent', x @ qa)
        kv_latent, k_rot = (x @ kva).split([kvb.size(0), ROPE], -1)
        kv_latent = capture('kv_latent', kv_latent)
        q = (rms_norm(q_latent, bf) @ qb).view(1, t, HEADS, QK).transpose(1, 2)
        kv = (rms_norm(kv_latent, bf) @ kvb).view(1, t, HEADS, NOPE + VALUE).transpose(1, 2)
        q_plain, q_rot = q.split([NOPE, ROPE], -1)
        k_plain, v = kv.split([NOPE, VALUE], -1)
        k_rot = self.rope(k_rot.view(1, 1, t, ROPE)).expand(-1, HEADS, -1, -1)
        q = capture('Q', torch.cat([q_plain, self.rope(q_rot)], -1).contiguous())
        k = capture('K', torch.cat([k_plain, k_rot], -1).contiguous())
        v = capture('V', v.contiguous())
        # Match the fusion kernel's Q/K/V widths. Discard the zero value channels.
        padded = torch.nn.functional.pad(v, (0, QK - VALUE))
        ctx = tn.npu_fusion_attention(q, k, padded, HEADS, 'BNSD', atten_mask=self.mask,
                                      scale=QK ** -.5, keep_prob=1., next_tockens=0)[0]
        return capture('proj', ctx[..., :VALUE].transpose(1, 2).reshape(t, HEADS * VALUE) @ wo)

    def experts(self, u, capture):
        wr, w1, w2, ws1, ws2 = self.weights[5:]
        p, ids = route(capture('router', u @ wr), self.bias, self.topk, capture=capture)
        # All ids 0..255 are exactly representable in BF16. Keep integer ids for dispatch.
        capture('ids', ids.to(bf))
        p = capture('prob', p)
        z, idx = tn.npu_moe_token_permute(u, ids.int())
        ordered = ids.flatten().sort().values.int()
        groups = tn.npu_moe_compute_expert_tokens(ordered, self.num_experts).long()
        gate, up = capture('gmm1', GMM.apply(z, w1, groups)).chunk(2, -1)
        act = capture('swiglu', capture.swiglu(gate, up))
        y = capture('expert', GMM.apply(act, w2, groups))
        routed = capture('combine', tn.npu_moe_token_unpermute(y, idx, probs=p))
        gate, up = capture('shared_gate', u @ ws1).chunk(2, -1)
        shared = capture('shared', capture.swiglu(gate, up, shared=True) @ ws2)
        return routed + shared

    def run(self):
        capture = Checkpoints(FWD, BWD)

        h = self.x + self.attention(capture.norm1(self.x, bf), capture)
        y = self.experts(capture.norm2(h, bf), capture)
        out = capture('out', h + y)
        return capture.finish(torch, out, self.dy, self.x, self.weights, DW)
