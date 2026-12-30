"""Compare complete, independently produced reports without importing torch."""
import argparse
from collections import Counter, defaultdict
import datetime
import json
from pathlib import Path
import re
import sys

from .cases import SUITES, _unique_keys, expand, spec_for
from .models import MODELS


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load_json(text):
    return json.loads(text, object_pairs_hook=_unique_keys)


def read(path):
    return load_json(path.read_text(encoding='utf-8-sig'))


def identity(job):
    """The slot records execution order, not case identity."""
    spec = spec_for(MODELS[job['model']], job.get('path'))
    params = {'tokens', 'seed', *spec.PARAMETERS}
    require(set(job) == params | {'model', 'round', 'slot'}, 'Invalid plan fields')
    require(all(type(job[k]) is int and job[k] > 0 for k in ('round', 'slot')), 'Invalid plan position')
    expand(spec, [job['tokens']], [job['seed']], **{k: [job[k]] for k in spec.PARAMETERS})
    return tuple(sorted((k, v) for k, v in job.items() if k != 'slot'))


def check_checkpoints(checkpoints, plan):
    paths = defaultdict(set)
    for job in plan:
        paths[job['model']].add(job.get('path'))
    require(isinstance(checkpoints, dict) and checkpoints.keys() == paths.keys(),
            'checkpoints models differ from plan')
    for model, variants in paths.items():
        actual = checkpoints[model]
        require(isinstance(actual, dict) and actual.keys() == {p or 'block' for p in variants},
                f'checkpoints paths differ from plan for {model}')
        for path in variants:
            name = path or 'block'
            keys = actual[name]
            expected = spec_for(MODELS[model], path).KEYS
            require(isinstance(keys, list) and all(isinstance(k, str) for k in keys)
                    and Counter(keys) == Counter(expected),
                    f'Invalid checkpoints for {model}.{name}')


def check_tensors(tensors, expected):
    require(isinstance(tensors, dict) and set(tensors) == set(expected), 'Missing or unexpected tensors')
    for key, t in tensors.items():
        require(set(t) == {'shape', 'dtype', 'sha256'} and isinstance(t['dtype'], str)
                and t['dtype'] and isinstance(t['shape'], list)
                and all(type(n) is int and n >= 0 for n in t['shape'])
                and re.fullmatch('[0-9a-f]{64}', t['sha256']), 'Invalid tensor digest: ' + key)


class Snapshot:
    def __init__(self, path):
        summary = read(path / 'summary.json')
        require(summary['status'] == 'PASS', 'Self-check status: ' + str(summary['status']))
        require(all(summary[k] == 0 for k in ('errors', 'reference_errors', 'total_errors', 'skipped_cases')),
                'Self-check contains errors or skipped cases')
        require('digests' in summary, 'No digests, rerun with digest collection enabled')
        meta = summary['digests']
        self.run_id = summary['run_id']
        require(re.fullmatch('[0-9a-f]{32}', self.run_id), 'Invalid report identity')
        require('label' in summary['args'] and isinstance(summary['args']['label'], str),
                'Missing or invalid args.label')
        self.label = summary['args']['label']
        self.suite = summary['args']['suite']
        require(self.suite in (None, *SUITES), 'Unknown suite')
        self.env = {k: summary['env'][k] for k in ('arch', 'python', 'device_name', 'torch', 'torch_npu')}
        self.env.update({k: meta[k] for k in ('driver', 'cann', 'models_sha256')})
        for key, value in self.env.items():
            require(isinstance(value, str) and value.strip().casefold() not in ('', 'unknown'),
                    f'Missing or unknown runtime metadata: {key}')
        require(meta['algorithm'] == 'sha256', 'Unknown digest algorithm')
        plan = read(path / 'plan.json')
        require(isinstance(plan, list) and plan and len(plan) == summary['planned_cases'], 'Invalid plan')
        self.plan = Counter(identity(job) for job in plan)
        require(set(summary['args']['models']) == {job['model'] for job in plan}, 'Model list differs from plan')
        require('checkpoints' in summary, 'Missing summary.checkpoints')
        check_checkpoints(summary['checkpoints'], plan)
        n = summary['cases']
        require(type(n) is int and n >= len(plan) and n == meta['cases'] and summary['steps'] >= n,
                'Incomplete run or missing digests')
        self.rows = defaultdict(list)
        seen = set()
        with (path / 'digests.jsonl').open(encoding='utf-8-sig') as fp:
            for line in fp:
                row = load_json(line)
                i = row['case']
                require(type(i) is int and 1 <= i <= n and i not in seen, 'Invalid or duplicate case number')
                seen.add(i)
                cycle, pos = divmod(i - 1, len(plan))
                job = plan[pos]
                require(row['run_id'] == self.run_id and row['pair'] == 'AB' and row['cycle'] == cycle + 1
                        and all(row[k] == v for k, v in job.items()), 'Digest does not match run and plan')
                spec = spec_for(MODELS[job['model']], job.get('path'))
                check_tensors(row['inputs'], [*spec.INPUTS, *('weight.' + k[1:] for k in spec.DW)])
                check_tensors(row['outputs'], spec.KEYS)
                fp32 = getattr(spec, 'FP32', ())
                for key, tensor in row['outputs'].items():
                    dtype = 'torch.float32' if key in fp32 else 'torch.bfloat16'
                    if hasattr(spec, 'DTYPES'):
                        dtype = 'torch.' + spec.DTYPES[job['precision']]
                    require(tensor['dtype'] == dtype, 'Unexpected checkpoint dtype: ' + key)
                self.rows[identity(job)].append(row)
        require(len(seen) == n, 'Incomplete digest file')
        self.counts = Counter({key: len(rows) for key, rows in self.rows.items()})


def delta(counts):
    return [dict(dict(k), count=n) for k, n in counts.items()]


def order(row):
    # Repeated instances of an identical configuration may be reordered.
    return json.dumps([row['inputs'], row['outputs']], sort_keys=True)


def compare(ref, target):
    require(ref.run_id != target.run_id, 'Reference and target are the same run')
    env = {k: [v, target.env[k]] for k, v in ref.env.items() if v != target.env[k]}
    if env or ref.suite != target.suite or ref.plan != target.plan or ref.counts != target.counts:
        return dict(status='INCOMPATIBLE', compared_cases=0, environment=env,
                    suites=[ref.suite, target.suite], missing_plan=delta(ref.plan - target.plan),
                    extra_plan=delta(target.plan - ref.plan), missing=delta(ref.counts - target.counts),
                    extra=delta(target.counts - ref.counts))

    cases = []
    counts = Counter()
    for key, rows in ref.rows.items():
        for a, b in zip(sorted(rows, key=order), sorted(target.rows[key], key=order)):
            status = 'PASS'
            for group, mismatch in [('inputs', 'INPUT_MISMATCH'), ('outputs', 'MISMATCH')]:
                keys = sorted(k for k in a[group] if a[group][k] != b[group][k])
                if keys:
                    status = mismatch
                    break
            counts[status] += 1
            cases.append(dict(dict(key), reference_case=a['case'], target_case=b['case'],
                              status=status, keys=keys))
    status = next(s for s in ('MISMATCH', 'INPUT_MISMATCH', 'PASS') if counts[s])
    return dict(status=status, compared_cases=len(cases), counts=dict(counts), cases=cases)


INVALID = (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError)


def evaluate(reference, targets):
    result = dict(reference=str(reference), targets=[])
    try:
        ref = Snapshot(reference)
    except INVALID as exc:
        return dict(result, status='INCONCLUSIVE', error='Invalid reference: ' + str(exc))
    result.update(reference_label=ref.label, reference_run_id=ref.run_id, environment=ref.env)
    for path in targets:
        details = dict(path=str(path), compared_cases=0)
        try:
            target = Snapshot(path)
            details.update(label=target.label, run_id=target.run_id)
            details.update(compare(ref, target))
        except INVALID as exc:
            details.update(status='INCONCLUSIVE', error=str(exc))
        result['targets'].append(details)
    states = Counter(t['status'] for t in result['targets'])
    result['counts'] = dict(states)
    result['status'] = next(s for s in ('MISMATCH', 'INPUT_MISMATCH', 'INCONCLUSIVE', 'INCOMPATIBLE', 'PASS')
                            if states[s])
    return result


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--compare', action='store_true', required=True)
    parser.add_argument('--reference', required=True, type=Path, help='Known-good self-check report directory')
    parser.add_argument('--target', required=True, type=Path, nargs='+', help='Target self-check report directories')
    parser.add_argument('--output', type=Path, default=Path('results'))
    args = parser.parse_args(argv)
    result = evaluate(args.reference, args.target)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    folder = args.output.resolve() / ('compare_' + stamp)
    try:
        folder.mkdir(parents=True)
        (folder / 'summary.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    except OSError as exc:
        print(exc, file=sys.stderr)
        return 1
    print('Report:', folder)
    if 'error' in result:
        print(result['error'], file=sys.stderr)
    for target in result['targets']:
        print(target['status'], target['path'], target.get('error', target.get('counts', '')))
    print('Overall:', result['status'])
    return {'PASS': 0, 'MISMATCH': 2, 'INPUT_MISMATCH': 2,
            'INCONCLUSIVE': 3, 'INCOMPATIBLE': 3}[result['status']]
