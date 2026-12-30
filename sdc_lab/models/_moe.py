"""Shared BF16 NPU primitives for single-device MoE models."""
from ._common import init_npu

REQUIRED = ('npu_grouped_matmul', 'npu_fusion_attention', 'npu_moe_token_permute',
            'npu_moe_compute_expert_tokens', 'npu_moe_token_unpermute')


def resize_experts(torch, gate_up, down, width):
    """Resize only routed channels after generating all inputs at the default width."""
    original = down.size(1)

    def resize(x, axis):
        if width < original:
            return x.narrow(axis, 0, width).contiguous()
        shape = list(x.shape)
        shape[axis] = width - original
        extra = torch.randn(shape, device=x.device, dtype=x.dtype) * .02
        return torch.cat([x, extra], dim=axis)

    with torch.no_grad():
        # Gate and Up share the same channel indices as the Down projection.
        gate, up = gate_up.chunk(2, dim=-1)
        gate_up = torch.cat([resize(gate, 2), resize(up, 2)], dim=2)
        down = resize(down, 1)
    return gate_up.requires_grad_(), down.requires_grad_()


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
