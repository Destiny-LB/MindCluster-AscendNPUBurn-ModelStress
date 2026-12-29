"""Experiment 7: vary scheduling while preserving every MLA forward checkpoint."""
import argparse
from collections import Counter
from contextlib import nullcontext
import csv
import hashlib
import json
from pathlib import Path
import time

from . import compare, digests, execution, mla_bridge as bridge, mla_continuity as continuity
from . import mla_numeric
from .models._common import rms_norm
from .models.projection import Spec
from .report import now

FILE = 'schedule.json'
# Each successive contrast changes data construction, precision or the reduction width.
CASES = {
    'control': ('float16', 12288, 'direct'),
    'model': ('float16', 12288, 'normal'),
    'bf16': ('bfloat16', 12288, 'normal'),
    'edge': ('bfloat16', 12289, 'normal'),
}
KEYS = (*bridge.FWD, 'out')
BATCH = {g: 16 for g in 'DEF'}
ASYNC = {'A': 10, 'C': 10, 'F': 2}
# Experiment 9. Sweep length at depth 2, then vary depth at 16 and 64.
# r16 uses the same five batches of KV buffers across all three queue depths.
BURST_CASES = ('control', 'model_unit_w', 'inv3', 'model')
BURSTS = {f'b{n}q{q}': (n, q, 0)
          for n, depths in [(1, (0, 2)), (4, (2,)), (8, (2,)), (16, (0, 1, 2, 4)),
                            (32, (2,)), (64, (0, 1, 2, 4))] for q in depths}
BURSTS.update({f'r16q{q}': (16, q, 80) for q in (1, 2, 4)})


def plan(case, reverse):
    if case == 'burst':
        cases, groups = BURST_CASES, BURSTS
    elif case == 'numeric':
        cases, groups = mla_numeric.CASES, mla_numeric.GROUPS
    else:
        cases, groups = (CASES if case == 'all' else (case,)), 'ABCDEF'
    jobs = [(c, g) for c in cases for g in groups]
    return jobs[::-1] if reverse else jobs


def operands(case, seed, device):
    import torch
    precision, hidden, source = CASES[case]
    dtype = getattr(torch, precision)
    if source == 'direct':
        torch.manual_seed(seed)
        torch.npu.manual_seed(seed)
        return tuple(torch.empty(shape, dtype=dtype, device=device).normal_(0, 1)
                     for shape in bridge.CASE['shape'])
    params = dict(hidden=hidden, width=bridge.N, precision='fp16' if dtype == torch.float16 else 'bf16',
                  profile=source)
    block = bridge.SPECS['mla_projection'].bind(params).Model(bridge.T, seed, **params)
    # Hold the left operand fixed for A-F. Pre-normalization is outside the timed graph.
    return rms_norm(block.x.detach(), dtype), block.weights[0].detach()


class Forward:
    def __init__(self, x, w, group):
        self.x, self.w = x, w
        self.spec = Spec('mla_schedule', (), ('kv',) if group == 'A' else KEYS, (), (),
                         str(x.dtype).split('.')[-1])
        self.calls = 0
        self.ptrs = None
        self.ring = None

    def project(self):
        if self.ring is None:
            kv = self.x @ self.w
        else:
            import torch
            kv = self.ring[len(self.ptrs) % len(self.ring)]
            torch.mm(self.x, self.w, out=kv)
        self.calls += 1
        if self.ptrs is not None:
            self.ptrs.append(kv.data_ptr())
        return kv

    def finish(self, kv):
        import torch
        if self.spec.forward == ('kv',):
            return {'kv': kv}
        latent, rope = kv.split([512, 64], -1)
        norm = rms_norm(latent, kv.dtype)
        return dict(kv=kv, kv_norm=norm, rope_input=rope, out=torch.cat((norm, rope), -1))

    def run(self):
        return self.finish(self.project())


def forward_batch(model, group, n):
    if group in BURSTS or group in 'EF':
        projections = [model.project() for _ in range(n)]
        return [model.finish(kv) for kv in projections]
    return [model.run() for _ in range(n)]


def flags(batch, ref):
    import torch
    checks = []
    for row in batch:
        if row.keys() != ref.keys():
            raise ValueError('Checkpoint set changed')
        for k, expected in ref.items():
            if row[k].shape != expected.shape or row[k].dtype != expected.dtype:
                raise ValueError('Unexpected shape/dtype at ' + k)
            checks.append((row[k] != expected).any())
    return torch.stack(checks).reshape(len(batch), len(ref))


class Queue:
    """Keep complete outputs alive until the consumer has finished reading them."""
    def __init__(self, stream, depth, steps, ref):
        import torch
        self.stream = stream
        self.ref = ref
        self.pending = [None] * depth
        self.results = torch.empty((steps, len(ref)), device=ref['kv'].device, dtype=torch.bool)
        self.producer = torch.npu.current_stream()
        stream.wait_stream(self.producer)

    def submit(self, slot, start, batch):
        import torch
        slot %= len(self.pending)
        if self.pending[slot] is not None:
            self.pending[slot][0].synchronize()
        ready, done = torch.npu.Event(), torch.npu.Event()
        ready.record(self.producer)
        with torch.npu.stream(self.stream):
            self.stream.wait_event(ready)
            self.results[start:start+len(batch)].copy_(flags(batch, self.ref))
            done.record(self.stream)
        self.pending[slot] = (done, batch)


def measure(group, model, ref, steps, stream):
    import torch
    width, depth, ring = BURSTS.get(group, (BATCH.get(group, 1), ASYNC.get(group, 0), 0))
    model.ptrs = []
    checked = []
    torch.npu.synchronize()
    if group in BURSTS:
        torch.npu.reset_peak_memory_stats()
        if ring:
            # submit() waits on the old slot after computing a new batch. Thus
            # depth+1 live batches are needed before a producer can wrap safely.
            if ring < width * (depth + 1) or ring % width:
                raise ValueError('KV ring too small or misaligned')
            model.ring = [torch.empty_like(ref['kv']) for _ in range(ring)]
    start = time.perf_counter()
    queue = Queue(stream, depth, steps, ref) if depth else None
    try:
        for j in range(0, steps, width):
            batch = forward_batch(model, group, min(width, steps-j))
            if queue:
                queue.submit(j // width, j, batch)
            else:
                checked.extend(flags(batch, ref).int().cpu().tolist())
            del batch
    finally:
        if queue:
            stream.synchronize()
    if queue:
        checked = queue.results.int().cpu().tolist()
    torch.npu.synchronize()
    seconds = time.perf_counter() - start
    extra = {}
    if group in BURSTS:
        extra = dict(width=width, depth=depth, ring=ring, peak_bytes=torch.npu.max_memory_allocated())
        if ring and (len(set(model.ptrs[:ring])) != min(steps, ring) or model.ptrs[ring:] != model.ptrs[:-ring]):
            raise RuntimeError('Unexpected KV address rotation')
        model.ring = None
    if len(checked) != steps or len(model.ptrs) != steps:
        raise RuntimeError('Incomplete projection/check count')
    hits = {str(i): [k for k, bad in zip(ref, row) if bad]
            for i, row in enumerate(checked, 1) if any(row)}
    return dict(steps=steps, seconds=seconds, errors=len(hits), hits=hits,
                first_step=int(next(iter(hits))) if hits else None,
                keys=dict(Counter(k for keys in hits.values() for k in keys)),
                **continuity.addresses(model.ptrs), **extra)


def disagreements(rows):
    # No reliance on the A reference. Compare all available copies of each checkpoint.
    seen = {}
    for row in rows:
        for key, digest in row.get('reference', {}).items():
            seen.setdefault(key, {})[row['group']] = digest
    return {k: list(v) for k, v in seen.items() if any(t != next(iter(v.values())) for t in v.values())}


def status(report):
    rows = report['rows']
    if any(not r['pair'] for r in rows):
        return 'UNSTABLE_REFERENCE'
    if any(r['pair'] != 'AB' or r['errors'] for r in rows) or any(report['disagreements'].values()):
        return 'MISMATCH'
    return 'PASS'


def collect(args, report):
    import torch
    numeric = args.case == 'numeric'
    draw = mla_numeric.operands if args.case in ('numeric', 'burst') else operands
    if numeric:
        report['stats'] = {}
    stream = torch.npu.Stream(device=args.device)
    cursor = 0
    jobs = plan(args.case, args.reverse)
    for index, (case, group) in enumerate(jobs):
        if case not in report['inputs']:
            x, w = draw(case, args.seed, 'npu:%d' % args.device)
            report['inputs'][case] = [bridge.tensor(x), bridge.tensor(w)]
            if numeric:
                report['stats'][case] = [mla_numeric.stats(x), mla_numeric.stats(w)]
        model = Forward(x, w, group)
        model.run()
        log = bridge.Evidence()
        ref, pair = execution.establish_reference(model.spec, model, log)
        row = dict(case=case, group=group, pair=pair, events=log.events,
                   steps=0, errors=0, first_step=None, keys={}, hits={})
        if ref is not None:
            row['reference'] = {k: bridge.tensor(t) for k, t in ref.items()}
            if numeric:
                row['kv_stats'] = mla_numeric.stats(ref['kv'])
            row['offset'] = cursor + model.calls
            row.update(measure(group, model, ref, args.steps, stream))
            if any(bridge.tensor(t) != row['reference'][k] for k, t in ref.items()):
                raise RuntimeError('Reference changed during measurement')
            del ref
        cursor += model.calls
        report['rows'].append(row)
        if index + 1 == len(jobs) or jobs[index + 1][0] != case:
            if [bridge.tensor(x), bridge.tensor(w)] != report['inputs'][case]:
                raise RuntimeError('Input or weight changed during measurement')
            report['disagreements'][case] = disagreements([r for r in report['rows'] if r['case'] == case])
        save(args, report)
        print(case, group, pair, row['errors'], '/', row['steps'], flush=True)
    report['matmuls'] = cursor


def save(args, report):
    path = args.output / FILE
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)

def run(args, report):
    env = bridge.FULL.setup(args.device)
    source = hashlib.sha256()
    files = [__file__, bridge.__file__, continuity.__file__, compare.__file__, execution.__file__]
    configs = CASES
    if args.case in ('numeric', 'burst'):
        files.append(mla_numeric.__file__)
        configs = mla_numeric.CASES
    for file in files:
        source.update(Path(file).read_text(encoding='utf-8').encode())
    report.update(env=dict(**env, **digests.runtime_versions()), code=source.hexdigest(),
                  models=digests.model_signature(), inputs={}, rows=[], disagreements={},
                  configs={c: configs[c] for c, _ in plan(args.case, args.reverse)})
    path = args.output / 'profile'
    tracing = nullcontext()
    if args.profile:
        from torch_npu import profiler as p
        tracing = p.profile(activities=[p.ProfilerActivity.CPU, p.ProfilerActivity.NPU],
                            schedule=p.schedule(wait=0, warmup=0, active=1, repeat=1),
                            experimental_config=p._ExperimentalConfig(profiler_level=p.ProfilerLevel.Level1,
                                                                      export_type=p.ExportType.Text),
                            on_trace_ready=p.tensorboard_trace_handler(str(path.resolve())))
    with tracing as trace:
        collect(args, report)
        if args.profile:
            trace.step()
    if args.profile:
        try:
            table, = path.rglob('kernel_details.csv')
            with table.open(encoding='utf-8-sig') as f:
                kernels = list(csv.DictReader(f))
            report['timing'] = {
                case: continuity.timing([r for r in report['rows'] if r['case'] == case],
                                        kernels, report['matmuls'], BATCH)
                for case in report['inputs']}
        except (ValueError, OSError, KeyError, ArithmeticError) as exc:
            report['timing_error'] = str(exc)
            print('Timing unavailable:', exc)
    return status(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', required=True, type=int)
    parser.add_argument('--label', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--case', choices=['all', *CASES, 'numeric', 'burst'], default='all',
                        help='all: experiment 7, numeric: experiment 8, burst: experiment 9')
    parser.add_argument('--seed', type=int, default=2123)
    parser.add_argument('--reverse', action='store_true')
    parser.add_argument('--steps', type=int, default=36)
    parser.add_argument('--profile', action='store_true')
    args = parser.parse_args()
    if args.case in ('numeric', 'burst') and args.profile:
        parser.error('Experiments 8 and 9 use unprofiled measurements only')
    if args.steps <= 0 or (args.profile and args.steps != 96):
        parser.error('Positive steps required, use --steps 96 with --profile')
    args.output.mkdir(parents=True)
    report = dict(start=now(), status='RUNNING', device=args.device, label=args.label, case=args.case,
                  seed=args.seed, steps=args.steps, reverse=args.reverse, profile=args.profile)
    try:
        report['status'] = run(args, report)
    except Exception as exc:
        report.update(status='RUNTIME_ERROR', error=str(exc))
        raise
    finally:
        report['end'] = now()
        save(args, report)
        print(report['status'], args.output.resolve())
    return {'PASS': 0, 'MISMATCH': 2, 'UNSTABLE_REFERENCE': 3}[report['status']]


if __name__ == '__main__':
    raise SystemExit(main())
