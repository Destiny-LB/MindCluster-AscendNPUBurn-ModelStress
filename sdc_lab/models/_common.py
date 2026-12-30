"""Single-NPU initialization and shared BF16 model helpers."""
import importlib


def init_npu(index, required):
    torch = importlib.import_module('torch')
    tn = importlib.import_module('torch_npu')
    if not torch.npu.is_available() or not 0 <= index < torch.npu.device_count():
        raise RuntimeError('No accessible NPU at container logical index %d' % index)
    torch.npu.set_device(index)
    torch.use_deterministic_algorithms(True)
    env = dict(device_name=torch.npu.get_device_name(index), torch=torch.__version__,
               torch_npu=getattr(tn, '__version__', 'unknown'),
               visible_count=torch.npu.device_count(),
               missing_ops=[name for name in required if not hasattr(tn, name)])
    return torch, tn, 'npu:%d' % index, torch.bfloat16, env


def rms_norm_fp32(a):
    return a * (a.square().mean(dim=-1, keepdim=True) + 1e-6).rsqrt()


def rms_norm(t, dtype):
    return rms_norm_fp32(t.float()).to(dtype)


def rotary_pairs(x, cos, sin):
    # DS RoPE uses adjacent real/imaginary pairs, broadcast across heads.
    import torch
    a, b = x.unflatten(-1, (x.shape[-1] // 2, 2)).unbind(-1)
    return torch.stack((a * cos - b * sin, b * cos + a * sin), -1).flatten(-2)


class Checkpoints:
    """Collect the declared activations and gradients for one forward/backward pass."""

    def __init__(self, forward, backward, *, normalize=rms_norm_fp32):
        self.normalize = normalize
        self.forward = forward
        self.backward = backward
        self.values = {}

    def __call__(self, name, tensor):
        if name in self.forward:
            self.values[name] = tensor.detach()
        key = 'd_' + name
        if key in self.backward:
            def save(grad):
                self.values[key] = grad.detach()
            tensor.register_hook(save)
        return tensor

    def norm1(self, x, dtype):
        # Isolate the branch from the residual. Backward visits the FP32
        # input before the cast returns its gradient to the BF16 view.
        branch = self('norm1_input', x.view_as(x))
        a = self('norm1_input_fp32', branch.float())
        return self('norm1', self.normalize(a).to(dtype))

    def norm2(self, h, dtype):
        # A view gives this branch its own gradient hook. A hook on h would
        # also include the residual gradient added by the other consumer.
        branch = self('norm2_input', h.view_as(h))
        a = self('norm2_input_fp32', branch.float())
        return self('norm2', self.normalize(a).to(dtype))

    def swiglu(self, gate, up, *, shared=False):
        # Observe the gradient entering SiLU backward before its derivative can mask it.
        from torch.nn.functional import silu
        name = 'shared_silu' if shared else 'silu'
        return self(name, silu(gate)) * up

    def finish(self, torch, out, dy, x, weights, dw_names):
        if len(weights) != len(dw_names):
            raise ValueError('Weight gradient names must match model weights')
        grads = torch.autograd.grad(out, (x,) + weights, dy)
        self.values.update(zip(['dx'] + dw_names, grads))
        expected = set(self.forward + self.backward + dw_names)
        if self.values.keys() != expected:
            raise RuntimeError('Unexpected checkpoint set: %s' % (expected ^ self.values.keys()))
        return self.values
