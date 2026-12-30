"""Build the training plan without importing torch or accessing devices."""
from dataclasses import dataclass
import itertools


@dataclass(frozen=True)
class ModelCase:
    model: str
    tokens: int
    seed: int
    params: dict

    def describe(self):
        return dict(model=self.model, tokens=self.tokens, seed=self.seed, **self.params)


def expand(spec, lengths=None, seeds=None, *, smoke=False, **params):
    if lengths is None:
        lengths = [spec.SMOKE_LENGTH if smoke else spec.DEFAULT_LENGTH]
    if seeds is None:
        seeds = [spec.SMOKE_SEED] if smoke else spec.SEEDS
    if not lengths or not seeds:
        raise ValueError('Empty model case list')
    if any(type(t) is not int or t not in spec.LENGTHS for t in lengths):
        raise ValueError('Supported sequence lengths: %s' % (sorted(spec.LENGTHS),))
    if any(type(s) is not int or not 0 <= s < 2**63 for s in seeds):
        raise ValueError('Seeds must be non-negative signed 64-bit integers')

    schema = spec.PARAMETERS
    unknown = params.keys() - schema.keys()
    if unknown:
        raise ValueError('Unsupported parameters: %s' % sorted(unknown))
    choices = []
    for key, (default, allowed) in schema.items():
        values = params.get(key, [default])
        if not values or any(type(v) is not int or v not in allowed for v in values):
            raise ValueError('%s must be one of %s' % (key, list(allowed)))
        choices.append(values)
    return [ModelCase(spec.name, t, s, dict(zip(schema, values)))
            for t, s, *values in itertools.product(lengths, seeds, *choices)]


def schedule(groups):
    """Alternate models, visiting each requested combination once."""
    return [case for row in itertools.zip_longest(*groups) for case in row if case is not None]
