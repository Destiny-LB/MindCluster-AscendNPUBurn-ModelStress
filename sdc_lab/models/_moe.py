"""Shared BF16 NPU primitives for single-device MoE models."""
from ._common import init_npu

REQUIRED = ('npu_grouped_matmul', 'npu_fusion_attention', 'npu_moe_token_permute',
            'npu_moe_compute_expert_tokens', 'npu_moe_token_unpermute')


def init_moe(index, *, bind_device):
    torch, tn, device, bf, env = init_npu(index, REQUIRED, bind_device=bind_device)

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
