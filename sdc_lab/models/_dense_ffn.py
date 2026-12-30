"""Dense FFN forward path with independent, consecutive Gate/Up projections."""
from ._common import init_npu, rms_norm

LENGTHS = (1024,)
EXTRA_LENGTHS = (512, 1536, 2048, 4096)
SMOKE_LENGTH = 1024
PARAMETERS = {
    'path': ('ffn', ('ffn',)),
    'hidden': (4096, (2048, 3072, 4096, 8192)),
    'precision': ('fp16', ('fp16', 'bf16', 'fp32')),
    'profile': ('unit', ('scaled', 'unit')),
    'window': (32, (1, 8, 16, 32, 64)),
}
KEYS = ['gate_up', 'swiglu', 'out']
INPUTS = ('x', 'gate_up', 'down')
DW = []
DTYPES = {'fp16': 'float16', 'bf16': 'bfloat16', 'fp32': 'float32'}


def setup(index):
    global torch, device
    torch, _, device, _, env = init_npu(index, ())
    return env


def output_dtype(gold):
    import torch
    dtype = gold['gate_up'].dtype
    if dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise RuntimeError('Unexpected FFN dtype')
    return dtype


def validate(tokens, params):
    # One window retains all three observations for exact first-error evidence.
    size = 4 if params['precision'] == 'fp32' else 2
    if 7 * tokens * params['hidden'] * params['window'] * size > 8 * 1024**3:
        raise ValueError('FFN window outputs exceed 8 GiB, reduce --window')


class Model:
    weights = ()

    def __init__(self, tokens, seed, *, path, hidden, precision, profile, window):
        self.window = window
        self.unit = profile == 'unit'
        dtype = getattr(torch, DTYPES[precision])
        rng = torch.Generator().manual_seed(seed)

        def draw(*shape, scale=1.):
            return (torch.randn(shape, generator=rng) * scale).to(device=device, dtype=dtype)

        self.x = rms_norm(draw(tokens, hidden), dtype)
        self.gate_up = draw(hidden, 4 * hidden, scale=1. if self.unit else hidden ** -.5)
        self.down = draw(2 * hidden, hidden, scale=(2 * hidden) ** -.5)

    def finish(self, raw):
        # Keep the unscaled projection for comparison. Bound the FP16 product.
        if raw.dtype != self.x.dtype:
            raise RuntimeError('Unexpected projection precision')
        gate, up = (raw * .5 if self.unit else raw).chunk(2, -1)
        act = torch.nn.functional.silu(gate) * up
        return dict(gate_up=raw, swiglu=act, out=self.x + act @ self.down)

    def run(self):
        return self.finish(self.x @ self.gate_up)

    def run_window(self):
        projections = [self.x @ self.gate_up for _ in range(self.window)]
        # Drain only after the last projection. Keep no extra reference to
        # completed outputs while the runner checks the remaining batches.
        for i in range(self.window):
            yield self.finish(projections[i])
            projections[i] = None
