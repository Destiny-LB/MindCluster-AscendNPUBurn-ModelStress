"""Opt-in projection experiments. Keep direct MatMul controls out of model coverage."""
from dataclasses import dataclass, replace

from ._common import Checkpoints, init_npu, rms_norm

PRECISIONS = {'fp32': 'float32', 'hf32': 'float32', 'fp16': 'float16', 'bf16': 'bfloat16'}
# Group, common scale of normalized SwiGLU and Wdown, upstream gradient gain.
FFN_SCALES = {
    'sigma1': ('A', 1., 1.),
    'sigma3': ('D', 3., 1.),
    'sigma8': ('G', 8., 1.),
    'sigma1_dy64': ('O', 1., 64.),
    'sigma8_dy_div64': ('P', 8., 1. / 64),
}
PROFILES = ('normal', 'sparse', 'small', 'wide', 'model', *FFN_SCALES)
SUITES = {'projection': ('ffn_block', 'mla_projection'),
          'ffn_scaling': ('ffn_block',),
          'transfer': ('linear_probe', 'swiglu_block', 'ffn_block')}


@dataclass(frozen=True)
class Spec:
    name: str
    shapes: tuple
    forward: tuple
    backward: tuple
    DW: tuple
    dtype: str = ''

    @property
    def INPUTS(self):
        return ('x', 'dy') if self.backward else ('x', 'down_weight')

    @property
    def KEYS(self):
        return [*self.forward, *self.backward, *self.DW]

    @property
    def LENGTHS(self):
        return sorted({s[0] for s in self.shapes})

    @property
    def PARAMETERS(self):
        return dict(hidden=(self.shapes[0][1], {s[1] for s in self.shapes}),
                    width=(self.shapes[0][2], {s[2] for s in self.shapes}),
                    precision=('fp32', tuple(PRECISIONS)), profile=('normal', PROFILES))

    def validate(self, tokens, hidden, width, precision, profile):
        if (tokens, hidden, width) not in self.shapes:
            raise ValueError('Unregistered projection geometry')
        if self.name == 'linear_probe':
            if profile not in ('sigma3', 'sigma8', 'normal', 'model') or precision != 'fp32':
                raise ValueError('Invalid MatMul control')
        elif profile in FFN_SCALES:
            if self.name != 'ffn_block' or precision != 'fp32' or (tokens, hidden, width) != LARGE:
                raise ValueError('High-amplitude controls require the large FP32 FFN')
        elif self.name == 'mla_projection' and profile == 'model':
            raise ValueError('Invalid projection profile')

    def bind(self, params):
        return replace(self, dtype=PRECISIONS[params['precision']])

    def setup(self, index):
        global torch, tn, device
        torch, tn, device, _, env = init_npu(index, ())
        return env

    def Model(self, tokens, seed, **params):
        return Block(self, tokens, seed, **params)


LARGE = (4096, 4096, 11056)
FFN_DW = ('dWdown', 'dWgate_up')
FFN_BWD = ('dx', 'd_gate_up', 'd_swiglu')
SPECS = {
    'linear_probe': Spec('linear_probe', (LARGE,), ('down',), (), ()),
    'swiglu_block': Spec('swiglu_block', (LARGE,), ('gate_up', 'swiglu', 'down'), FFN_BWD, FFN_DW),
    'ffn_block': Spec('ffn_block', (LARGE, (8192, 2048, 4096), (129, 2048, 6145)),
                      ('norm', 'gate_up', 'swiglu', 'down', 'out'), (*FFN_BWD, 'd_norm', 'd_down'), FFN_DW),
    'mla_projection': Spec('mla_projection', ((8192, 12288, 576),),
                           ('norm', 'kv', 'kv_norm', 'rope_input'), ('dx', 'd_norm', 'd_kv'), ('dWkva',)),
}


class Block:
    def __init__(self, spec, tokens, seed, *, hidden, width, precision, profile):
        self.spec = spec
        self.match_rms = profile in FFN_SCALES
        self.hf32 = precision == 'hf32'
        self.dtype = dtype = getattr(torch, spec.dtype)
        torch.manual_seed(seed)
        torch.npu.manual_seed(seed)

        def sample(m, n, scale=1.):
            t = torch.empty(m, n, dtype=torch.float32, device=device).normal_(0, scale)
            if profile == 'sparse':
                t.masked_fill_(torch.rand_like(t) < .1, 0.)
            return t.to(dtype)

        self.gain = {'small': .125, 'wide': 8.}.get(profile, 1.)
        _, sigma, dy_gain = FFN_SCALES.get(profile, (None, None, 1.))
        if spec.name == 'linear_probe':
            sigma = sigma or 1.
            self.weights = ()
            self.down_weight = sample(width, hidden, .02 if profile == 'model' else sigma)
            self.x = sample(tokens, width, sigma)
            return

        def weight(m, n, gain=1.):
            return sample(m, n, .02 if profile == 'model' else gain / m**.5).requires_grad_()

        if spec.name == 'mla_projection':
            self.weights = (weight(hidden, width, self.gain),)
            out_dim = width
        else:
            # Draw Wdown first to share it with the model-scale linear control.
            if sigma:
                # Match the control's Wdown exactly. Keep the non-Gaussian SwiGLU
                # activation and only match its RMS to the requested scale.
                down = sample(width, hidden, sigma).requires_grad_()
                self.gain = sigma
            else:
                down = weight(width, hidden, self.gain)
            self.weights = (down, weight(hidden, 2 * width))
            out_dim = hidden
        self.x = sample(tokens, hidden).requires_grad_()
        self.dy = sample(tokens, out_dim)
        if dy_gain != 1.:
            self.dy = self.dy * dy_gain

    def run(self):
        matmul = tn.npu.matmul
        previous = matmul.allow_hf32
        try:
            matmul.allow_hf32 = self.hf32
            if matmul.allow_hf32 != self.hf32:
                raise RuntimeError('Failed to select requested MatMul precision')
            return self._compute()
        finally:
            matmul.allow_hf32 = previous

    def _compute(self):
        spec = self.spec
        if spec.name == 'linear_probe':
            return {'down': torch.matmul(self.x, self.down_weight)}
        capture = Checkpoints(spec.forward, spec.backward)
        x = self.x
        if spec.name != 'swiglu_block':
            x = capture('norm', rms_norm(x, self.dtype))
        if spec.name == 'mla_projection':
            kv = capture('kv', (x * self.gain) @ self.weights[0])
            latent, rope = kv.split([512, 64], -1)
            out = torch.cat((capture('kv_norm', rms_norm(latent, self.dtype)),
                             capture('rope_input', rope)), -1)
        else:
            down, gate_up = self.weights
            gate, up = capture('gate_up', x @ gate_up).chunk(2, -1)
            z = torch.nn.functional.silu(gate) * up
            if self.match_rms:
                z = rms_norm(z, self.dtype)
            z = capture('swiglu', z * self.gain)
            out = capture('down', z @ down)
            if spec.name == 'ffn_block':
                out = capture('out', self.x + out)
        return capture.finish(torch, out, self.dy, self.x, self.weights, spec.DW)
