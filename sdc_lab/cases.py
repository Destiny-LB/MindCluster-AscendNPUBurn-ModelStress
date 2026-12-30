"""Build hardware-independent schedules from validated model parameters or offline suites."""
from dataclasses import dataclass, field
import itertools
import json
from pathlib import Path

LIBRARY = Path(__file__).resolve().parents[1] / 'cases'
SUITES = ('baseline', 'coverage', 'rotation')


@dataclass(frozen=True)
class ModelCase:
    tokens: int
    seed: int
    params: dict = field(default_factory=dict)

    def describe(self):
        return dict(tokens=self.tokens, seed=self.seed, **self.params)


def spec_for(spec, path=None):
    if path is None:
        return spec
    if not isinstance(path, str) or path not in getattr(spec, 'PATHS', {}):
        raise ValueError('Unsupported model path: %r' % path)
    return spec.PATHS[path]


def dimensions(spec, lengths=None, seeds=None, *, smoke=False):
    lengths = lengths if lengths is not None else ([spec.SMOKE_LENGTH] if smoke else spec.LENGTHS)
    seeds = seeds if seeds is not None else ([2123] if smoke else [2123, 2124])
    if not lengths or not seeds:
        raise ValueError('Empty model case list')
    allowed = (*spec.LENGTHS, *getattr(spec, 'EXTRA_LENGTHS', ()))
    if any(type(t) is not int or t not in allowed for t in lengths):
        raise ValueError('Supported sequence lengths: %s' % (sorted(allowed),))
    if any(type(s) is not int or not 0 <= s < 2**63 for s in seeds):
        raise ValueError('Seeds must be non-negative signed 64-bit integers')
    return list(lengths), list(seeds)


def expand(spec, lengths=None, seeds=None, *, smoke=False, **params):
    lengths, seeds = dimensions(spec, lengths, seeds, smoke=smoke)
    schema = getattr(spec, 'PARAMETERS', {})
    unknown = params.keys() - schema.keys()
    if unknown:
        raise ValueError('Unsupported parameters: %s' % sorted(unknown))
    choices = []
    for key, (default, allowed) in schema.items():
        values = params.get(key, [default])
        if not values or any(type(v) is not type(default) or v not in allowed for v in values):
            raise ValueError('%s must be one of %s' % (key, list(allowed)))
        choices.append(values)
    rows = [ModelCase(t, s, dict(zip(schema, values)))
            for t, s, *values in itertools.product(lengths, seeds, *choices)]
    if hasattr(spec, 'validate'):
        for row in rows:
            spec.validate(row.tokens, row.params)
    return rows


def _unique_keys(pairs):
    obj = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError('Duplicate JSON key %r' % k)
        obj[k] = v
    return obj


def load_suite(name, spec, suite, root=LIBRARY):
    if suite not in SUITES:
        raise ValueError('Unknown suite: %s' % suite)
    path = Path(root) / name / (suite + '.json')
    try:
        data = json.loads(path.read_text(encoding='utf-8-sig'), object_pairs_hook=_unique_keys)
        if (not isinstance(data, dict) or set(data) != {'model', 'suite', 'rounds'}
                or data['model'] != name or data['suite'] != suite):
            raise ValueError('Invalid model or suite header')
        rounds = data['rounds']
        if not isinstance(rounds, list) or not rounds or (suite != 'rotation' and len(rounds) != 1):
            raise ValueError('Expected one round or a nonempty rotation')
        result = []
        for number, rows in enumerate(rounds, 1):
            if not isinstance(rows, list) or not rows:
                raise ValueError('Empty or invalid round %d' % number)
            cases, seen = [], set()
            for index, row in enumerate(rows, 1):
                if not isinstance(row, dict):
                    raise ValueError('Expected a case object')
                variant = spec_for(spec, row.get('path'))
                schema = variant.PARAMETERS
                required = {'tokens', 'seed', *schema}
                if set(row) != required:
                    raise ValueError('Round %d case %d needs %s' % (number, index, sorted(required)))
                params = {k: [row[k]] for k in schema}
                case, = expand(variant, [row['tokens']], [row['seed']], **params)
                identity = tuple(sorted(row.items()))
                if identity in seen:
                    raise ValueError('Duplicate case in round %d at index %d' % (number, index))
                seen.add(identity)
                cases.append(case)
            result.append(cases)
        return result
    except (OSError, ValueError) as exc:
        raise ValueError('%s: %s' % (path, exc)) from exc


@dataclass(frozen=True)
class ScheduledCase:
    model: str
    round: int
    slot: int
    case: ModelCase

    def describe(self):
        return dict(model=self.model, round=self.round, slot=self.slot, **self.case.describe())


def schedule(libraries, selected_round=None):
    """Interleave models within each round. Never repeat a shorter library to fill a gap."""
    count = max(map(len, libraries.values()))
    if selected_round is not None and not 1 <= selected_round <= count:
        raise ValueError('Round must be between 1 and %d' % count)
    numbers = [selected_round] if selected_round is not None else range(1, count + 1)
    plan = []
    for number in numbers:
        active = {m: rounds[number - 1] for m, rounds in libraries.items() if number <= len(rounds)}
        for slot, row in enumerate(itertools.zip_longest(*active.values()), 1):
            for model, case in zip(active, row):
                if case is not None:
                    plan.append(ScheduledCase(model, number, slot, case))
    return plan
