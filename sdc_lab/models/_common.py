"""BF16 model helpers. Device binding belongs to the selected execution backend."""
import importlib


def init_npu(index, required, *, bind_device):
    torch = importlib.import_module('torch')
    tn = importlib.import_module('torch_npu')
    if not torch.npu.is_available() or not 0 <= index < torch.npu.device_count():
        raise RuntimeError('No accessible NPU at container logical index %d' % index)
    if bind_device:
        torch.npu.set_device(index)
    elif torch.npu.current_device() != index:
        raise RuntimeError('The NPU-Burn worker is bound to a different device')
    torch.use_deterministic_algorithms(True)
    env = dict(device_name=torch.npu.get_device_name(index), torch=torch.__version__,
               torch_npu=getattr(tn, '__version__', 'unknown'),
               visible_count=torch.npu.device_count(),
               missing_ops=[name for name in required if not hasattr(tn, name)])
    return torch, tn, 'npu:%d' % index, torch.bfloat16, env


def rms_norm(t, dtype):
    a = t.float()
    return (a * (a.square().mean(dim=-1, keepdim=True) + 1e-6).rsqrt()).to(dtype)


class Checkpoints:
    """Collect the declared activations and gradients for one forward/backward pass."""

    def __init__(self, forward, backward):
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

    def finish(self, torch, out, dy, x, weights, dw_names):
        if len(weights) != len(dw_names):
            raise ValueError('Weight gradient names must match model weights')
        grads = torch.autograd.grad(out, (x,) + weights, dy)
        self.values.update(zip(['dx'] + dw_names, grads))
        expected = set(self.forward + self.backward + dw_names)
        if self.values.keys() != expected:
            raise RuntimeError('Unexpected checkpoint set: %s' % (expected ^ self.values.keys()))
        return self.values
