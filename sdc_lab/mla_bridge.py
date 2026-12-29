"""Paired FP16 MatMul / MLA experiment and common native MatMul helpers."""
import argparse
from collections import Counter
from copy import copy
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import time

from . import compare, digests, execution
from .models._common import Checkpoints, rms_norm
from .models.projection import Spec, SPECS
from .report import now

T, H, N = 8192, 12288, 576
CASE = dict(dtype='float16', shape=[[T, H], [H, N]], pattern='gauss_random')
PARAMS = dict(hidden=H, width=N, precision='fp16', profile='unit')
FULL = SPECS['mla_projection'].bind(PARAMS)
FWD = ('kv', 'kv_norm', 'rope_input')
PARTIAL = {g: Spec('bridge_' + g, (), f, b, w, 'float16') for g, f, b, w in [
    ('B', ('kv',), (), ()), ('C', FWD, (), ()),
    ('D', FWD, ('dx', 'd_kv'), ('dWkva',))]}


def native_setup(root, device, steps):
    if not root:
        root = importlib.metadata.distribution('ascend_npu_burn').locate_file('ascend_npu_burn')
    root = Path(root).resolve(strict=True)
    sys.path[:0] = [str(root), str(root.parent)]
    from benchmarks.op.matmul import MatmulOp
    from common.tensor_info import TensorInfo
    from detect.sdc.sdc_detect import SDCDetect
    from entity.context import TaskContext

    # Match the 26.2.0 CLI and scheduler, not the TensorInfo class default.
    TensorInfo.create_from_init = False
    files = ['benchmarks.op.matmul', 'benchmarks.op.template.single', 'detect.sdc.sdc_detect',
             'common.tensor_info', 'common.data_load']
    hashes = {}
    for name in files:
        path = Path(sys.modules[name].__file__).resolve()
        path.relative_to(root)
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()

    class Capture(MatmulOp):
        calls = 0

        def run(self, mapping):
            out = super().run(mapping)
            if not self.calls:
                self.x, self.w, self.golden = mapping['x1'], mapping['x2'], out
            elif self.x is not mapping['x1'] or self.w is not mapping['x2']:
                raise RuntimeError('Native operands changed during a subcase')
            self.calls += 1
            return out

    ctx = TaskContext(device=device, task_config={'run_count': steps}, detect_instance=SDCDetect())
    version = root / 'version.info'
    return Capture(ctx), dict(files=hashes, direct=True,
                              version=version.read_text().splitlines()[0] if version.exists() else None)


def tensor(t):
    return dict(**digests.fingerprint(t), stride=list(t.stride()))


def measured_native(op, steps):
    import torch
    torch.npu.synchronize()
    start = time.monotonic()
    result = op.subcase_run(CASE, 0, 'MatmulOp')
    torch.npu.synchronize()
    elapsed = time.monotonic() - start
    if (op.calls != steps + 1 or result.run_count != steps or result.skipped or result.timeout_flag
            or any(e.error_type != 'SDC' for e in result.error_records)):
        raise RuntimeError('Native subcase incomplete or failed')
    if not torch.isfinite(op.golden).all().item():
        raise RuntimeError('Nonfinite native reference')
    return dict(group='A', steps=steps, seconds=elapsed, errors=result.error_count,
                first_step=next((int(e.step) + 1 for e in result.error_records), None),
                pair='native', keys={'kv': result.error_count} if result.error_count else {},
                reference={'kv': tensor(op.golden)}, left=tensor(op.x), right=tensor(op.w))


class Partial:
    def __init__(self, group, x, w, dy):
        self.spec = PARTIAL[group]
        self.x = x.detach().requires_grad_(group == 'D')
        self.w = w.detach().requires_grad_(group == 'D')
        self.dy = dy

    def run(self):
        import torch
        spec = self.spec
        kv = self.x @ self.w
        if spec is PARTIAL['B']:
            return {'kv': kv}
        if spec is PARTIAL['C']:
            latent, rope = kv.split([512, 64], -1)
            norm = rms_norm(latent, kv.dtype)
            torch.cat((norm, rope), -1)
            return dict(kv=kv, kv_norm=norm, rope_input=rope)
        capture = Checkpoints(spec.forward, spec.backward)
        latent, rope = capture('kv', kv).split([512, 64], -1)
        out = torch.cat((capture('kv_norm', rms_norm(latent, kv.dtype)),
                         capture('rope_input', rope)), -1)
        return capture.finish(torch, out, self.dy, self.x, (self.w,), spec.DW)


class Evidence:
    def __init__(self):
        self.events = []

    def count_error(self, *, reference):
        self.events.append(dict(kind='REFERENCE_ERROR'))

    def event(self, kind, **fields):
        self.events.append(dict(kind=kind, **fields))


def measured_model(group, model, steps):
    import torch
    spec = model.spec
    # Reconstruct the actual E/F left operand from the recorded warmup norm.
    # Both use unit gain. B-D pass the original views directly to MatMul.
    warm = model.run()
    if group in PARTIAL:
        left, right = model.x, model.w
    else:
        left, right = warm['norm'] * model.gain, model.weights[0]
    row = dict(group=group, steps=0, errors=0, keys={}, first_step=None,
               left=tensor(left), right=tensor(right), raw=tensor(model.x))
    if spec.backward:
        row['dy'] = tensor(model.dy)
    del warm, left, right
    log = Evidence()
    ref, pair = execution.establish_reference(spec, model, log)
    row.update(pair=pair, events=log.events)
    if ref is None:
        return row
    row['reference'] = {k: tensor(v) for k, v in ref.items()}
    hits = Counter()
    torch.npu.synchronize()
    start = time.monotonic()
    for i in range(1, steps + 1):
        current = model.run()
        keys = compare.differences(spec, ref, current)
        if keys:
            hits.update(keys)
            row['errors'] += 1
            if row['first_step'] is None:
                row['first_step'] = i
                log.event('DETAIL', case_step=i, differences=[
                    compare.mismatch_details(spec, k, ref[k], current[k]) for k in keys])
        del current
    torch.npu.synchronize()
    row.update(steps=steps, seconds=time.monotonic()-start, keys=dict(hits))
    return row


def check(rows):
    by = {r['group']: r for r in rows}
    if set(by) != set('ABCDEF') or len(rows) != 6:
        raise ValueError('Incomplete A-F plan')
    a, e, f = by['A'], by['E'], by['F']
    for g in 'BCD':
        if any(by[g][k] != a[k] for k in ('left', 'right')):
            raise ValueError(f'Operand mismatch A/{g}')
    if e['raw'] != a['left'] or e['right'] != a['right'] or e['left'] == a['left']:
        raise ValueError('Invalid normalization control')
    if not (by['D']['dy'] == e['dy'] == f['dy']):
        raise ValueError('Unexpected upstream gradient change')
    if f['raw'] == e['raw'] or f['right'] == e['right']:
        raise ValueError('Missing independent M01 draw')
    # A reference can itself be wrong. Preserve differences even on faulty cards.
    return [g for g in 'BCD' if by[g]['pair'] and
            by[g]['reference']['kv'] != a['reference']['kv']]


def run(args, report):
    import torch
    env = FULL.setup(args.device)
    op, native = native_setup(args.burn_root, args.device, args.steps)
    report.update(env=dict(**env, **digests.runtime_versions()), native=native,
                  models=digests.model_signature(), case=CASE, rows=[])
    torch.manual_seed(args.seed)
    torch.npu.manual_seed(args.seed)
    a = measured_native(op, args.steps)
    report['rows'].append(a)
    save(args, report)
    f = FULL.Model(T, args.seed, **PARAMS)
    e = copy(f)
    e.x, e.weights, e.dy = op.x.detach().requires_grad_(), (op.w.detach().requires_grad_(),), f.dy
    models = {g: Partial(g, op.x, op.w, f.dy) for g in PARTIAL}
    models.update(E=e, F=f)
    for g in ('FEDCB' if args.reverse else 'BCDEF'):
        report['rows'].append(measured_model(g, models[g], args.steps))
        save(args, report)
    report['kv_differences_vs_A'] = check(report['rows'])
    if tensor(op.x) != a['left'] or tensor(op.w) != a['right']:
        raise ValueError('Native operand changed after measurement')
    if any(not r['pair'] for r in report['rows']):
        return 'UNSTABLE_REFERENCE'
    if report['kv_differences_vs_A'] or any(r['errors'] or r['pair'] not in ('AB', 'native') for r in report['rows']):
        return 'MISMATCH'
    return 'PASS'


def save(args, report, filename='bridge.json'):
    path = args.output / filename
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)
    if report.get('rows'):
        row = report['rows'][-1]
        print(report['status'], row['group'], row['pair'], row['errors'], '/', row['steps'], flush=True)


def experiment_cli(execute, description, filename, *, profiling=False):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--device', type=int, required=True)
    parser.add_argument('--label', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--burn-root', help='Directory containing benchmarks/ and common/ from NPU-Burn')
    parser.add_argument('--seed', type=int, default=2123)
    parser.add_argument('--steps', type=int, default=3)
    parser.add_argument('--reverse', action='store_true')
    if profiling:
        parser.add_argument('--profile', action='store_true', help='Separate 96-step device timing run')
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error('steps must be positive')
    if profiling and args.profile and args.steps != 96:
        parser.error('--profile requires --steps 96')
    args.output.mkdir(parents=True)
    report = dict(start=now(), status='RUNNING', device=args.device, label=args.label,
                  seed=args.seed, steps=args.steps, reverse=args.reverse)
    try:
        report['status'] = execute(args, report)
    except Exception as exc:
        report.update(status='RUNTIME_ERROR', error=str(exc))
        raise
    finally:
        report['end'] = now()
        save(args, report, filename)
    return {'PASS': 0, 'MISMATCH': 2, 'UNSTABLE_REFERENCE': 3}[report['status']]


def main():
    return experiment_cli(run, __doc__, 'bridge.json')


if __name__ == '__main__':
    sys.exit(main())
