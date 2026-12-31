"""Core input variants for one model, parameter set and seed."""
from copy import copy
import math

from .training import core_input, core_seeds


def rms(array):
    import numpy as np
    return float(np.sqrt(np.mean(np.square(array), dtype=np.float64)))


def generate(key, variant, shape, seed, target):
    """Match the paired Full scale after shaping a deterministic CPU draw."""
    import numpy as np
    import torch
    gen = torch.Generator().manual_seed(core_seeds(seed)[key + '_seed'])
    z = torch.randn(shape, generator=gen)
    if (variant, key) == ('cs', 'x'):
        for i in range(1, shape[0]):
            z[i] = .9 * z[i - 1] + (1. - .9**2)**.5 * z[i]
    elif (variant, key) in (('cs', 'dy'), ('ou', 'x')):
        rng = np.random.default_rng(seed + (4202 if key == 'dy' else 4102))
        idx = rng.choice(z.numel(), size=max(1, round(z.numel() * .001)), replace=False)
        z.view(-1)[torch.from_numpy(idx.astype(np.int64))] *= 32.
    else:
        raise ValueError('Unexpected scaled operand')
    return (z * (target / rms(z.numpy()))).bfloat16()


class CoreGroup:
    """Retain only two Full scalars and one immutable Core model until OU finishes."""
    def __init__(self):
        self.scales = {}
        self.base = None

    def observe(self, gold):
        for key, name in [('x', 'embed'), ('dy', 'dout')]:
            scale = rms(gold[name].detach().cpu().float().contiguous().numpy())
            if math.isfinite(scale) and scale > 0:
                self.scales[key] = scale

    def build(self, case):
        if case.variant == 'ru':
            self.base = case.spec.build(case.tokens, case.seed, **case.params, **case.core_seeds)
            return self.base
        # Each view has its own reference and autograd graph. OU retains RU's dY.
        model = copy(self.base)
        shape = (case.tokens, case.spec.shape.hidden)
        x = generate('x', case.variant, shape, case.seed, self.scales['x'])
        model.x = core_input('x', x, None, shape, model.runtime).requires_grad_()
        if case.variant == 'cs':
            dy = generate('dy', 'cs', shape, case.seed, self.scales['dy'])
            model.dy = core_input('dy', dy, None, shape, model.runtime)
        return model
