"""Shared BF16 NPU primitives for single-device MoE models."""
from ._common import init_npu

REQUIRED = ('npu_grouped_matmul', 'npu_fusion_attention', 'npu_moe_token_permute',
            'npu_moe_compute_expert_tokens', 'npu_moe_token_unpermute')


def resize_channels(torch, x, axis, width):
    """Keep the leading channels and initialize only the extra ones."""
    if width <= x.size(axis):
        return x.narrow(axis, 0, width).contiguous()
    shape = list(x.shape)
    shape[axis] = width - x.size(axis)
    extra = torch.randn(shape, device=x.device, dtype=x.dtype) * .02
    return torch.cat([x, extra], dim=axis)


def resize_experts(torch, gate_up, down, width):
    """Resize paired SwiGLU projections, with or without a leading expert axis."""
    with torch.no_grad():
        gate, up = gate_up.chunk(2, dim=-1)
        gate_up = torch.cat([resize_channels(torch, x, -1, width) for x in (gate, up)], dim=-1)
        down = resize_channels(torch, down, -2, width)
    return gate_up.requires_grad_(), down.detach().requires_grad_()


def init_moe(index):
    torch, tn, device, bf, env = init_npu(index, REQUIRED)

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
