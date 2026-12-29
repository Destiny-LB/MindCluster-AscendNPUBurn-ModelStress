"""Experiment 6. FP16 MLA projection scheduling with every output checked."""
from collections import Counter
from contextlib import nullcontext
import csv
from decimal import Decimal
import hashlib
from pathlib import Path
from statistics import median
import time

from . import compare, digests, execution, mla_bridge as bridge

GROUPS = 'ABCDEFGHI'
DEPTH = 10
BATCH = {'F': 4, 'G': 16}
FILE = 'continuity.json'


def order(reverse):
    return 'A' + (GROUPS[:0:-1] if reverse else GROUPS[1:])


def addresses(ptrs):
    """Store reuse statistics only, never virtual addresses."""
    last, lags = {}, Counter()
    for i, p in enumerate(ptrs):
        if p in last:
            lags[str(i - last[p])] += 1
        last[p] = i
    return dict(slots=len(last), reuse=dict(lags))


class Projection(bridge.Partial):
    def __init__(self, group, op):
        super().__init__('C' if group in 'DE' else 'B', op.x, op.w, None)
        self.calls = 0
        self.ptrs = None

    def run(self):
        out = super().run()
        self.calls += 1
        if self.ptrs is not None:
            self.ptrs.append(out['kv'].data_ptr())
        return out


def asynchronous(model, gold, steps, stream):
    import torch
    flags = torch.empty(steps, device=gold.device, dtype=torch.bool)
    producer = torch.npu.current_stream()
    done = [None] * DEPTH
    live = [None] * DEPTH
    stream.wait_stream(producer)
    try:
        for i in range(steps):
            slot = i % DEPTH
            if done[slot] is not None:
                done[slot].synchronize()
            # Keep the old output alive until the next allocation, as in MatmulOp.
            x = model.run()['kv']
            live[slot] = x
            ready = torch.npu.Event()
            ready.record(producer)
            with torch.npu.stream(stream):
                stream.wait_event(ready)
                flags[i] = (x != gold).any()
                done[slot] = torch.npu.Event()
                done[slot].record(stream)
    finally:
        stream.synchronize()
    return [i for i, bad in enumerate(flags.int().cpu().tolist(), 1) if bad]


def batched(model, gold, steps, width):
    import torch
    hits = []
    for start in range(0, steps, width):
        batch = [model.run()['kv'] for _ in range(min(steps - start, width))]
        flags = torch.stack([(x != gold).any() for x in batch]).int().cpu().tolist()
        hits.extend(i for i, bad in enumerate(flags, start + 1) if bad)
        del batch
    return hits


def measure(group, model, ref, steps, stream, period=0.):
    import torch
    hits, keys = [], Counter()
    live = [None] * DEPTH
    torch.npu.synchronize()
    start = time.perf_counter()
    if group == 'C':
        hits = asynchronous(model, ref['kv'], steps, stream)
    elif group in BATCH:
        hits = batched(model, ref['kv'], steps, BATCH[group])
    else:
        spec = bridge.PARTIAL['C' if group == 'E' else 'B']
        for i in range(steps):
            if period:
                tick = time.perf_counter()
            out = model.run()
            bad = compare.differences(spec, ref, {'kv': out['kv']} if group == 'D' else out)
            if bad:
                hits.append(i + 1)
                keys.update(bad)
            if group == 'I':
                live[i % DEPTH] = out['kv']
            del out
            if period:
                remaining = period - (time.perf_counter() - tick)
                if remaining > 0:
                    time.sleep(remaining)
    torch.npu.synchronize()
    elapsed = time.perf_counter() - start
    if hits and not keys:
        keys['kv'] = len(hits)
    return dict(steps=steps, seconds=elapsed, errors=len(hits), keys=dict(keys),
                first_step=hits[0] if hits else None, hit_steps=hits)


def calibrate(model, ref):
    # Use H's own accepted KV for both pilots. D and H consume identical operands.
    d = bridge.Partial('C', model.x, model.w, None)
    samples = [measure('D', d, ref, 96, None) for _ in range(3)]
    target = median(x['seconds'] / x['steps'] for x in samples)
    pilot = measure('H', model, ref, 128, None, target)
    return dict(target_s=target, period_s=max(0., 2 * target - pilot['seconds'] / 128),
                samples=samples + [pilot])


def status(report):
    rows = report['rows']
    if any(not r['pair'] for r in rows):
        return 'UNSTABLE_REFERENCE'
    if (report['kv_differences_vs_A'] or
            any(r['errors'] or r['pair'] not in ('native', 'AB') for r in rows) or
            any(s['errors'] for s in report.get('calibration', {}).get('samples', []))):
        return 'MISMATCH'
    return 'PASS'


def collect(args, report, op):
    import torch
    ptrs = []
    native_run = op.run

    def capture(mapping):
        out = native_run(mapping)
        if op.calls > 1:  # Exclude the native golden call.
            ptrs.append(out.data_ptr())
        return out

    op.run = capture
    torch.manual_seed(args.seed)
    torch.npu.manual_seed(args.seed)
    a = bridge.measured_native(op, args.steps)
    a.update(addresses(ptrs), offset=1)
    report['rows'].append(a)
    bridge.save(args, report, FILE)
    stream = torch.npu.Stream(device=args.device)
    cursor = 1 + args.steps
    for group in order(args.reverse)[1:]:
        model = Projection(group, op)
        model.run()
        log = bridge.Evidence()
        ref, pair = execution.establish_reference(model.spec, model, log)
        row = dict(group=group, pair=pair, events=log.events, left=a['left'], right=a['right'],
                   errors=0, steps=0, first_step=None, keys={}, hit_steps=[])
        if ref is not None:
            digest = {k: bridge.tensor(t) for k, t in ref.items()}
            row['reference'] = digest
            if digest['kv'] != a['reference']['kv']:
                report['kv_differences_vs_A'].append(group)
            if group == 'D':
                ref = {'kv': ref['kv']}
            period = 0.
            if group == 'H':
                report['calibration'] = calibrate(model, ref)
                period = report['calibration']['period_s']
                cursor += 3 * 96  # D pilots use their own projection.
            row['offset'] = cursor + model.calls
            model.ptrs = []
            row.update(measure(group, model, ref, args.steps, stream, period))
            row.update(addresses(model.ptrs))
            if any(bridge.tensor(t) != digest[k] for k, t in ref.items()):
                raise ValueError('Reference changed during group ' + group)
            del ref
        cursor += model.calls
        report['rows'].append(row)
        bridge.save(args, report, FILE)
    report['matmuls'] = cursor
    if bridge.tensor(op.x) != a['left'] or bridge.tensor(op.w) != a['right']:
        raise ValueError('Native operands changed during measurement')

def timing(rows, kernels, expected, batches=BATCH):
    """Locate measured intervals by counting the actual calls, including arbitration."""
    mats = sorted((k for k in kernels if 'matmul' in k['Type'].lower()),
                  key=lambda k: Decimal(k['Start Time(us)']))
    if len(mats) != expected:
        raise ValueError(f'Expected {expected} MatMul kernels, found {len(mats)}')
    result = {}
    for row in rows:
        if not row['steps']:
            continue
        start = row['offset'] + 16
        sample = mats[start:start + 65]
        times = [Decimal(k['Start Time(us)']) for k in sample]
        periods = [b - a for a, b in zip(times, times[1:])]
        gaps = [p - Decimal(k['Duration(us)']) for k, p in zip(sample, periods)]
        if len(gaps) != 64 or min(gaps) < 0 or min(periods) <= 0:
            raise ValueError('Invalid MatMul intervals')
        group = row['group']
        item = dict(gap_us=float(median(gaps)), duty=float(1 - sum(gaps) / sum(periods)))
        if group in batches:
            item['boundary_us'] = float(median(gaps[batches[group]-1::batches[group]]))
        result[group] = item
    return result


def run(args, report):
    env = bridge.FULL.setup(args.device)
    op, native = bridge.native_setup(args.burn_root, args.device, args.steps)
    from common.const import SINGLE_OUTPUT_SIZE
    if SINGLE_OUTPUT_SIZE != DEPTH:
        raise RuntimeError('Unexpected NPU-Burn check queue depth')
    source = hashlib.sha256()
    for file in (__file__, bridge.__file__, compare.__file__, execution.__file__):
        source.update(Path(file).read_text(encoding='utf-8').encode())
    report.update(env=dict(**env, **digests.runtime_versions()), native=native,
                  models=digests.model_signature(), code=source.hexdigest(), case=bridge.CASE,
                  rows=[], kv_differences_vs_A=[], profile=args.profile)
    path = args.output / 'profile'
    tracing = nullcontext()
    if args.profile:
        from torch_npu import profiler as p
        tracing = p.profile(activities=[p.ProfilerActivity.CPU, p.ProfilerActivity.NPU],
                            schedule=p.schedule(wait=0, warmup=0, active=1, repeat=1),
                            experimental_config=p._ExperimentalConfig(profiler_level=p.ProfilerLevel.Level1),
                            on_trace_ready=p.tensorboard_trace_handler(str(path.resolve())))
    with tracing as trace:
        collect(args, report, op)
        if args.profile:
            trace.step()
    if args.profile:
        try:
            table, = path.rglob('kernel_details.csv')
            with table.open(encoding='utf-8-sig') as f:
                report['timing'] = timing(report['rows'], csv.DictReader(f), report['matmuls'])
        except (ValueError, OSError, KeyError, ArithmeticError) as exc:
            report['timing_error'] = str(exc)
            print('Timing unavailable:', exc)
    return status(report)


if __name__ == '__main__':
    raise SystemExit(bridge.experiment_cli(run, __doc__, FILE, profiling=True))
