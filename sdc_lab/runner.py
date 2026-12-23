"""Model-neutral case rotation, reference checks and failure handling."""
import argparse
import itertools
import os
import platform
import sys
import time
import traceback

from .compare import differences, mismatch_details, nonfinite_keys
from .models import MODELS
from .report import Report, now


def parse(argv=None):
    p = argparse.ArgumentParser(description='MindCluster-AscendNPUBurn-ModelStress-Patch')
    p.add_argument('--model', choices=sorted(MODELS), default='simplified_qwen3')
    p.add_argument('--list-models', action='store_true', help='List registered models and exit')
    modes = p.add_mutually_exclusive_group()
    modes.add_argument('--check-env', action='store_true')
    modes.add_argument('--smoke', action='store_true', help='3 measured steps per selected case')
    p.add_argument('--device', type=int, default=0, help='Container logical index')
    p.add_argument('--label', default='', help='Optional host/card label for reporting')
    p.add_argument('--duration', type=int, default=3600, help='Total measurement seconds')
    p.add_argument('--case-duration', type=int, default=60)
    p.add_argument('--seq-length', type=int, nargs='+')
    p.add_argument('--seed', type=int, nargs='+')
    p.add_argument('--stop-on-error', action='store_true')
    p.add_argument('--output', default='results')
    args = p.parse_args(argv)
    if args.list_models:
        print('\n'.join(sorted(MODELS)))
        p.exit()
    model = MODELS[args.model]
    if args.seq_length and not set(args.seq_length).issubset(model.LENGTHS):
        p.error('Supported sequence lengths for %s: %s' % (args.model, model.LENGTHS))
    if args.device < 0:
        p.error('Device index must be nonnegative')
    if min(args.duration, args.case_duration) < 1:
        p.error('Durations must be positive')
    args.seq_length = args.seq_length or ([model.SMOKE_LENGTH] if args.smoke else list(model.LENGTHS))
    args.seed = args.seed or ([2123] if args.smoke else [2123, 2124])
    return args


def run_case(report, t, seed, limit):
    args, info = report.args, report.info
    report.context = dict(tokens=t, seed=seed, case=info['cases'] + 1)
    report.event('INIT')
    spec = MODELS[args.model]
    model = spec.Model(t, seed)
    model.run()
    gold = model.run()
    invalid = nonfinite_keys(spec.KEYS, gold)
    if invalid:
        report.event('NONFINITE_REFERENCE', keys=invalid)
        return 'UNSTABLE_REFERENCE'
    for i in range(5):
        check = model.run()
        hits = differences(spec, gold, check)
        if hits:
            report.event('REFERENCE_MISMATCH', attempt=i+1, keys=hits)
            report.event('DETAIL', differences=[mismatch_details(spec, k, gold[k], check[k]) for k in hits])
            return 'UNSTABLE_REFERENCE'
        del check
    report.event('READY', golden_checks=5)
    prev = info['measured_s']
    start = time.monotonic()
    tick = start
    steps = 0
    while True:
        values = model.run()
        hits = differences(spec, gold, values)
        steps += 1
        info['steps'] += 1
        info['measured_s'] = prev + time.monotonic() - start
        if hits:
            info['errors'] += 1
            report.event('MISMATCH', keys=hits, case_step=steps)
            pause = time.monotonic()
            report.event('DETAIL', differences=[mismatch_details(spec, k, gold[k], values[k]) for k in hits])
            retries = []
            for _ in range(3):
                retries.append(differences(spec, gold, model.run()))
            report.event('RECHECK', mismatches=retries)
            if args.stop_on_error or all(retries):
                return 'MISMATCH'
            start += time.monotonic() - pause
        del values
        elapsed = time.monotonic() - start
        info['measured_s'] = prev + elapsed
        if (steps >= 3 if args.smoke else elapsed >= limit):
            break
        if time.monotonic() - tick >= 15:
            report.event('PROGRESS', case_step=steps, elapsed_s=round(elapsed, 2), errors=info['errors'])
            tick = time.monotonic()
    info['cases'] += 1
    report.event('CASE_DONE', case_steps=steps, elapsed_s=round(elapsed, 3),
                 ms_per_step=round(1000 * elapsed / steps, 3), errors=info['errors'])
    return None


def execute(report):
    args, info = report.args, report.info
    info['env'] = dict(arch=platform.machine(), python=sys.version.split()[0],
                       visible=os.environ.get('ASCEND_RT_VISIBLE_DEVICES'),
                       container_devices=os.environ.get('ASCEND_VISIBLE_DEVICES'))
    info['env'].update(MODELS[args.model].setup(args.device))
    report.event('ENV', **info['env'])
    if info['env']['missing_ops']:
        raise RuntimeError('Required torch_npu operators missing')
    if args.check_env:
        return 'ENV_OK'
    cases = [(t, s) for t in args.seq_length for s in args.seed]
    for i in range(len(cases)) if args.smoke else itertools.count():
        left = args.duration - info['measured_s']
        if not args.smoke and left <= 0:
            break
        status = run_case(report, *cases[i % len(cases)], min(args.case_duration, left))
        if status:
            return status
    return 'MISMATCH' if info['errors'] else 'PASS'


def main():
    args = parse()
    report = Report(args, MODELS[args.model].KEYS)
    try:
        status = execute(report)
    except KeyboardInterrupt:
        status = 'INTERRUPTED'
    except Exception:
        status = 'RUNTIME_ERROR'
        trace = traceback.format_exc()
        (report.dir / 'error.log').write_text(trace, encoding='utf-8')
        print(trace, file=sys.stderr)
    report.info.update(status=status, end=now())
    report.event('END', status=status, errors=report.info['errors'])
    return {'ENV_OK': 0, 'PASS': 0, 'MISMATCH': 2, 'UNSTABLE_REFERENCE': 3,
            'INTERRUPTED': 130}.get(status, 1)
