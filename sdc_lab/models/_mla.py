"""MLA and shared/routed experts for block replay and token-to-loss training."""
from ._common import rms_norm

GROUPS, ACTIVE_GROUPS = 8, 4
ROUTE_SCALE = 2.5


def route(logits, bias, topk, *, capture=None):
    """Select groups by top-two sum. Bias changes eligibility, never mixture weights."""
    import torch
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


def rotate_pairs(x, cos, sin):
    import torch
    a, b = x.unflatten(-1, (x.size(-1) // 2, 2)).unbind(-1)
    return torch.stack((a * cos - b * sin, b * cos + a * sin), -1).flatten(-2)


def attention(x, weights, capture, heads, cos, sin, mask, tn):
    import torch
    qa, qb, kva, kvb, wo = weights
    tokens, rank = x.size(0), kvb.size(0)
    qk, value = qb.size(1) // heads, wo.size(0) // heads
    rot = kva.size(1) - rank
    plain = qk - rot
    q_latent = capture('q_latent', x @ qa)
    kv_latent, k_rot = (x @ kva).split([rank, rot], -1)
    kv_latent = capture('kv_latent', kv_latent)
    q = (rms_norm(q_latent, x.dtype) @ qb).view(1, tokens, heads, qk).transpose(1, 2)
    kv = (rms_norm(kv_latent, x.dtype) @ kvb).view(1, tokens, heads, plain + value).transpose(1, 2)
    q_plain, q_rot = q.split([plain, rot], -1)
    k_plain, v = kv.split([plain, value], -1)
    k_rot = rotate_pairs(k_rot.view(1, 1, tokens, rot), cos, sin).expand(-1, heads, -1, -1)
    q = capture('Q', torch.cat([q_plain, rotate_pairs(q_rot, cos, sin)], -1).contiguous())
    k = capture('K', torch.cat([k_plain, k_rot], -1).contiguous())
    v = capture('V', v.contiguous())
    padded = torch.nn.functional.pad(v, (0, qk - value))
    ctx = tn.npu_fusion_attention(q, k, padded, heads, 'BNSD', atten_mask=mask,
                                  scale=qk ** -.5, keep_prob=1., next_tockens=0)[0]
    return capture('proj', ctx[..., :value].transpose(1, 2).reshape(tokens, heads * value) @ wo)


def experts(u, weights, capture, bias, topk, tn, gmm):
    import torch
    wr, w1, w2, ws1, ws2 = weights
    p, ids = route(capture('router', u @ wr), bias, topk, capture=capture)
    # Report integer IDs exactly (up to 256 experts). Dispatch with the original indices.
    capture('ids', ids.to(u.dtype))
    p = capture('prob', p)
    z, idx = tn.npu_moe_token_permute(u, ids.int())
    ordered = ids.flatten().sort().values.int()
    groups = tn.npu_moe_compute_expert_tokens(ordered, w1.size(0)).long()
    gate, up = capture('gmm1', gmm.apply(z, w1, groups)).chunk(2, -1)
    act = capture('swiglu', torch.nn.functional.silu(gate) * up)
    y = capture('expert', gmm.apply(act, w2, groups))
    routed = capture('combine', tn.npu_moe_token_unpermute(y, idx, probs=p))
    gate, up = capture('shared_gate', u @ ws1).chunk(2, -1)
    shared = capture('shared', (torch.nn.functional.silu(gate) * up) @ ws2)
    return routed + shared
