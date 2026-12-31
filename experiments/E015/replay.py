"""E015 adapters for the pinned full Blocks. No tensor generation inside measurement."""
from functools import partial
from types import SimpleNamespace

STATES = 3


def name(i, key):
    # Keep the leading d for weight gradient -> weight digest naming.
    return f'd{i+1}_{key}'


class Replay:
    def __init__(self, base, tokens, seed, *, path, window, **kwargs):
        if window != STATES or path not in ('inputs', 'joint'):
            raise ValueError('Invalid replay plan')
        self.base = base
        self.models = []
        for i in range(STATES):
            m = base.Model(tokens, seed + i*10000, **kwargs)
            if i:
                # Use the exact same x/dy in B and C, and freeze all non-training inputs.
                first = self.models[0]
                for key in base.INPUTS:
                    if key not in ('x', 'dy'):
                        setattr(m, key, getattr(first, key))
                if path == 'inputs':
                    m.weights = first.weights
            self.models.append(m)
            for key in base.INPUTS:
                setattr(self, name(i, key), getattr(m, key))
        self.weights = tuple(w for m in self.models for w in m.weights)

    def run(self):
        # A reference candidate contains all three states. AB/C arbitration
        # requires a complete finite pair; never mix states from different pairs.
        return {name(i, key): value for i, m in enumerate(self.models)
                for key, value in m.run().items()}

    def measure(self, gold, compare):
        refs = [{k: gold[name(i, k)] for k in self.base.KEYS} for i in range(STATES)]
        while True:
            for i, model in enumerate(self.models):
                values = model.run()
                hits = compare(self.base, refs[i], values)
                # The runner only needs tensors at the mismatched checkpoints.
                bad = {name(i, k): values[k] for k in hits}
                yield bad, list(bad), i == STATES-1
                del values, bad


def install(models):
    for base in models.values():
        def expand(keys):
            return [name(i, k) for i in range(STATES) for k in keys]
        for path in ('inputs', 'joint'):
            base.PATHS[path] = SimpleNamespace(
                setup=base.setup, LENGTHS=base.LENGTHS, EXTRA_LENGTHS=base.EXTRA_LENGTHS,
                SMOKE_LENGTH=base.SMOKE_LENGTH, Model=partial(Replay, base),
                PARAMETERS=dict(base.PARAMETERS, path=(path, (path,)), window=(STATES, (STATES,))),
                KEYS=expand(base.KEYS), DW=expand(base.DW), INPUTS=expand(base.INPUTS),
                FP32=expand(base.FP32))
