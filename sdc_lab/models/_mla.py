"""Multi-head latent attention with compressed Q and KV projections."""
from ._common import rms_norm


def rotate_pairs(x, cos, sin):
    import torch
    a, b = x.unflatten(-1, (x.size(-1) // 2, 2)).unbind(-1)
    return torch.stack((a * cos - b * sin, b * cos + a * sin), -1).flatten(-2)


def attention(x, w, capture, heads, cos, sin, mask, tn):
    import torch
    qa, qb, kva, kvb, wo = w['qa'], w['qb'], w['kva'], w['kvb'], w['o']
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
