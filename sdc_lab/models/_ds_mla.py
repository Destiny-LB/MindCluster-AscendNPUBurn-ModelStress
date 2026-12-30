"""DS MLA KV compression, expansion and rotary branch with a per-step dW."""
from ._common import init_npu, rms_norm, rotary_pairs

RANK, ROPE, EXPANDED = 512, 64, 2048
LENGTHS = (8192,)
EXTRA_LENGTHS = (1024, 2048, 4096)
SMOKE_LENGTH = 8192
PARAMETERS = {
    'path': ('mla', ('mla',)),
    'hidden': (12288, (2048, 4096, 8192, 12288)),
    'precision': ('fp16', ('fp16', 'bf16')),
    'profile': ('unit', ('unit', 'scaled')),
    'window': (64, (1, 8, 16, 32, 64)),
}
DTYPES = {'fp16': 'float16', 'bf16': 'bfloat16'}
INPUTS = ('x', 'kvb', 'cos', 'sin', 'd_kv', 'd_rot')
DW = ['dWkva']
KEYS = ['kv_proj', 'kv', 'k_rope', 'd_kv_proj', *DW]


def setup(index):
    global torch, device
    torch, _, device, _, env = init_npu(index, ())
    return env


def output_dtype(gold):
    dtype = gold['kv_proj'].dtype
    if dtype not in (torch.float16, torch.bfloat16):
        raise RuntimeError('Unexpected MLA dtype')
    return dtype


class Model:
    def __init__(self, tokens, seed, *, path, hidden, precision, profile, window):
        self.window = window
        dtype = getattr(torch, DTYPES[precision])
        rng = torch.Generator().manual_seed(seed)

        def draw(*shape, scale=1.):
            return (torch.randn(shape, generator=rng) * scale).to(device=device, dtype=dtype)

        self.x = rms_norm(draw(tokens, hidden), dtype)
        scale = 1. if profile == 'unit' else hidden ** -.5
        self.kva = draw(hidden, RANK + ROPE, scale=scale)
        self.weights = (self.kva,)
        self.kvb = draw(RANK, EXPANDED, scale=RANK ** -.5)
        angles = torch.arange(tokens).float()[:, None] * (10000. ** (-torch.arange(0, ROPE, 2).float() / ROPE))
        self.cos, self.sin = angles.cos().to(self.x), angles.sin().to(self.x)
        self.d_kv = draw(tokens, EXPANDED, scale=.02)
        self.d_rot = draw(tokens, ROPE, scale=.02)

    def _backward(self, raw, weight=None):
        if raw.dtype != self.x.dtype:
            raise RuntimeError('Unexpected projection precision')
        latent, rot = raw.split((RANK, ROPE), -1)
        kv = rms_norm(latent, raw.dtype) @ self.kvb
        k_rope = rotary_pairs(rot, self.cos, self.sin)
        targets = (raw,) if weight is None else (raw, weight)
        grads = torch.autograd.grad((kv, k_rope), targets, (self.d_kv, self.d_rot))
        row = dict(kv_proj=raw.detach(), kv=kv.detach(), k_rope=k_rope.detach(),
                   d_kv_proj=grads[0])
        if weight is not None:
            row['dWkva'] = grads[1]
        return row

    def run(self):
        # The single-step reference differentiates through the compression itself.
        weight = self.kva.detach().requires_grad_()
        return self._backward(self.x @ weight, weight)

    def run_window(self):
        projections = [self.x @ self.kva for _ in range(self.window)]
        rows = [self._backward(raw.requires_grad_()) for raw in projections]
        del projections
        # Each dW consumes its own upstream gradient. Never accumulate across steps.
        xt = self.x.T
        for row in rows:
            row['dWkva'] = xt @ row['d_kv_proj']
        for i in range(self.window):
            yield rows[i]
            rows[i] = None
