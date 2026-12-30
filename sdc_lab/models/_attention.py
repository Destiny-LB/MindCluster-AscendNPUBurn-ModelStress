"""Gated GQA and two causal, chunk-based training primitives. No torch import at discovery."""
from ._common import rms_norm


def gated_gqa(x, w, capture, shape, cos, sin, mask, tn):
    import torch

    def rotate(a):
        r, tail = a.split([shape.rotary, shape.dim - shape.rotary], -1)
        left, right = r.chunk(2, -1)
        rotated = r * cos + torch.cat((-right, left), -1) * sin
        return torch.cat((rotated, tail), -1).contiguous()

    t, qh, kh, d = x.size(0), shape.heads, shape.kv_heads, shape.dim
    q, gate = (x @ w['qgate']).view(1, t, qh, 2*d).chunk(2, -1)
    k, v = [(x @ w[key]).view(1, t, kh, d).transpose(1, 2).contiguous() for key in ('k', 'v')]
    q = capture('Q', rotate(rms_norm(q.transpose(1, 2), x.dtype)))
    k = capture('K', rotate(rms_norm(k, x.dtype)))
    v = capture('V', v)
    a = tn.npu_fusion_attention(q, k, v, qh, 'BNSD', atten_mask=mask,
                                scale=d ** -.5, keep_prob=1., next_tockens=0)[0]
    a = capture('attn', a.transpose(1, 2).reshape(t, -1))
    gated = capture('gated', a * gate.reshape(t, -1).sigmoid())
    return capture('proj', gated @ w['o'])


def linear(q, k, v, causal_mask, capture):
    """Normalized positive-feature attention. Carry FP32 KV/K prefixes between chunks.

    Shapes are [chunks, heads, tokens per chunk, head dim]. The current
    chunk is evaluated causally and excluded from the incoming state.
    """
    import torch
    from torch.nn import functional as F

    q = F.elu(q.float()) + 1.
    k = F.elu(k.float()) + 1.
    v32 = v.float()
    state = capture('state', (k.transpose(-2, -1) @ v32).cumsum(0))
    normalizer = capture('normalizer', k.sum(-2, keepdim=True).cumsum(0))

    def previous(a):
        return torch.cat((torch.zeros_like(a[:1]), a[:-1]), 0)

    local = (q @ k.transpose(-2, -1)).masked_fill(causal_mask, 0.)
    numerator = q @ previous(state) + local @ v32
    denominator = (q * previous(normalizer)).sum(-1, keepdim=True) + local.sum(-1, keepdim=True)
    return (numerator / denominator.clamp_min(1e-6)).to(v.dtype)


def sparse(q, k, v, causal_mask, capture, keep):
    """Select completed chunks with the first query of each chunk; gather only selected KV.

    The selector has no learned parameters or surrogate gradient. The local
    chunk is always included, with future tokens masked. Early chunks have
    fewer than 'keep' predecessors, so unused slots must be fully masked.
    """
    import torch
    chunks, heads, size, dim = q.shape
    if not 0 < keep < chunks - 1:
        raise ValueError('Sparse attention requires more history than the selection budget')
    with torch.no_grad():
        query = q[:, :, 0].float().mean(1)
        keys = k.float().mean(2).mean(1)
        scores = query @ keys.T
        pos = torch.arange(chunks, device=q.device)
        past = pos[:, None] > pos[None, :]
        indices = scores.masked_fill(~past, -float('inf')).topk(keep, dim=-1).indices
        valid = indices < pos[:, None]
        indices = indices.masked_fill(~valid, 0)
        capture('selected', indices.masked_fill(~valid, -1).float())
        history_mask = (~valid).unsqueeze(-1).expand(-1, -1, size).reshape(chunks, 1, 1, -1)
        mask = torch.cat((history_mask.expand(-1, 1, size, -1),
                          causal_mask.expand(chunks, 1, size, size)), -1)

    def selected(a):
        past_kv = a.index_select(0, indices.flatten()).view(chunks, keep, heads, size, dim)
        return torch.cat((past_kv.transpose(1, 2).flatten(2, 3), a), 2)

    logits = q @ selected(k).transpose(-2, -1)
    probs = (logits.float() * (dim ** -.5)).masked_fill(mask, -float('inf')).softmax(-1)
    return probs.to(v.dtype) @ selected(v)


def chunk_attention(kind, x, w, capture, shape, mask):
    qkv = (x @ w['qkv']).view(-1, shape.chunk, 3, shape.heads, shape.dim)
    q, k, v = [capture(name, a.transpose(1, 2).contiguous())
               for name, a in zip(('Q', 'K', 'V'), qkv.unbind(2))]
    if kind == 'linear':
        a = linear(q, k, v, mask, capture)
    else:
        a = sparse(q, k, v, mask, capture, shape.keep)
    a = capture('attn', a.transpose(1, 2).reshape(x.size(0), -1))
    return capture('proj', a @ w['o'])
