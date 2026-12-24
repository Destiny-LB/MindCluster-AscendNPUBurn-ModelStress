"""Validate and expand sequence lengths and seeds into model cases."""
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelCase:
    tokens: int
    seed: int


def dimensions(spec, lengths=None, seeds=None, *, smoke=False):
    lengths = lengths if lengths is not None else ([spec.SMOKE_LENGTH] if smoke else spec.LENGTHS)
    seeds = seeds if seeds is not None else ([2123] if smoke else [2123, 2124])
    if not lengths or not seeds:
        raise ValueError('Empty model case list')
    if not set(lengths).issubset(spec.LENGTHS):
        raise ValueError('Supported sequence lengths: %s' % (spec.LENGTHS,))
    if any(type(seed) is not int or not 0 <= seed < 2**63 for seed in seeds):
        raise ValueError('Seeds must be non-negative signed 64-bit integers')
    return list(lengths), list(seeds)


def expand(spec, lengths=None, seeds=None, *, smoke=False):
    lengths, seeds = dimensions(spec, lengths, seeds, smoke=smoke)
    return [ModelCase(t, s) for t in lengths for s in seeds]
