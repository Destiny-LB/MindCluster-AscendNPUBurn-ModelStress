"""Build the training plan without importing torch or accessing devices."""
from dataclasses import dataclass, replace
import itertools

from .models.training import TrainingSpec, core_seeds as default_core_seeds


@dataclass(frozen=True)
class ModelCase:
    spec: TrainingSpec
    tokens: int
    seed: int
    params: dict
    core_seeds: dict
    variant: str

    @property
    def model(self):
        return self.spec.name

    def describe(self):
        return dict(model=self.model, scope=self.spec.scope, variant=self.variant,
                    layers=len(self.spec.blocks), tokens=self.tokens, seed=self.seed, **self.params, **self.core_seeds)


def expand(spec, lengths=None, seeds=None, *, smoke=False, core_seeds=None, **params):
    if lengths is None:
        lengths = [spec.SMOKE_LENGTH if smoke else spec.DEFAULT_LENGTH]
    if seeds is None:
        seeds = [spec.SMOKE_SEED] if smoke else spec.SEEDS
    if not lengths or not seeds:
        raise ValueError('Empty model case list')
    if any(type(t) is not int or t not in spec.LENGTHS for t in lengths):
        raise ValueError('Supported sequence lengths: %s' % (sorted(spec.LENGTHS),))
    overrides = core_seeds or {}
    if overrides.keys() - {'x_seed', 'dy_seed'} or (overrides and spec.scope != 'core'):
        raise ValueError('Unexpected core inputs')
    configured_seeds = (v for v in overrides.values() if v is not None)
    if any(type(s) is not int or not 0 <= s < 2**63 for s in itertools.chain(seeds, configured_seeds)):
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
    variant = 'full' if spec.scope == 'full' else ('custom' if overrides else 'ru')
    jobs = []
    for t, s, *values in itertools.product(lengths, seeds, *choices):
        inputs = {}
        if spec.scope == 'core':
            # A null seed denotes a supplied tensor. Paths are not part of case identity.
            inputs = {**default_core_seeds(s), **overrides}
        jobs.append(ModelCase(spec, t, s, dict(zip(schema, values)), inputs, variant))
    return jobs


def variants(case, paired):
    """Only paired, generated inputs have a Full reference for scaling."""
    if paired and case.variant == 'ru':
        return [case, replace(case, variant='cs'), replace(case, variant='ou')]
    return [case]


def schedule(groups, *, paired=False):
    """Alternate models, keeping each Full and its Core variants adjacent."""
    return [job for row in itertools.zip_longest(*groups) for case in row if case is not None
            for job in variants(case, paired)]
