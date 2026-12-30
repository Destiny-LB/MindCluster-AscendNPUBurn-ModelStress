"""Shared BF16 NPU primitives for single-device MoE models."""
from ._common import init_npu

REQUIRED = ('npu_grouped_matmul', 'npu_fusion_attention', 'npu_moe_token_permute',
            'npu_moe_compute_expert_tokens', 'npu_moe_token_unpermute')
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


def init_moe(index, *, fused_attention=True):
    ops = [op for op in REQUIRED if fused_attention or op != 'npu_fusion_attention']
    torch, tn, device, bf, env = init_npu(index, ops)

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

    return torch, tn, device, bf, GroupedMM, env


def experts(u, w, capture, bias, topk, tn, gmm):
    import torch
    p, ids = route(capture('router', u @ w['r']), bias, topk, capture=capture)
    # Report integer IDs exactly (up to 64 experts). Dispatch with the original indices.
    capture('ids', ids.to(u.dtype))
    p = capture('prob', p)
    z, idx = tn.npu_moe_token_permute(u, ids.int())
    ordered = ids.flatten().sort().values.int()
    groups = tn.npu_moe_compute_expert_tokens(ordered, w['1'].size(0)).long()
    gate, up = capture('gmm1', gmm.apply(z, w['1'], groups)).chunk(2, -1)
    act = capture('swiglu', torch.nn.functional.silu(gate) * up)
    y = capture('expert', gmm.apply(act, w['2'], groups))
    routed = capture('combine', tn.npu_moe_token_unpermute(y, idx, probs=p))
    gate, up = capture('shared_gate', u @ w['s1']).chunk(2, -1)
    shared = capture('shared', (torch.nn.functional.silu(gate) * up) @ w['s2'])
    return routed + shared
