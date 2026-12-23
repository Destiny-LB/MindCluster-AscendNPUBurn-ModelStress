"""Shared BF16 NPU primitives for single-device MoE models."""
import importlib

REQUIRED = ('npu_grouped_matmul', 'npu_fusion_attention', 'npu_moe_token_permute',
            'npu_moe_compute_expert_tokens', 'npu_moe_token_unpermute')


def init_moe(index):
    torch = importlib.import_module('torch')
    tn = importlib.import_module('torch_npu')
    if not torch.npu.is_available() or not 0 <= index < torch.npu.device_count():
        raise RuntimeError('No accessible NPU at container logical index %d' % index)
    torch.npu.set_device(index)
    torch.use_deterministic_algorithms(True)
    device = 'npu:%d' % index
    bf = torch.bfloat16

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

    missing = [name for name in REQUIRED if not hasattr(tn, name)]
    env = dict(device_name=torch.npu.get_device_name(index), torch=torch.__version__,
                torch_npu=getattr(tn, '__version__', 'unknown'),
                visible_count=torch.npu.device_count(), missing_ops=missing)
    return torch, tn, device, bf, GroupedMM, env


def rms_norm(t, dtype):
    a = t.float()
    return (a * (a.square().mean(dim=-1, keepdim=True) + 1e-6).rsqrt()).to(dtype)
