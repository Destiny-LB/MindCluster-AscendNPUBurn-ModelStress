"""Model-neutral case rotation, reference checks and failure handling."""
import argparse
import itertools
import sys
import traceback

from .cases import dimensions, expand
from .execution import prepare, run_case
from .models import MODELS
from .report import Report, now


def parse(argv=None):
    p = argparse.ArgumentParser(description='Single-NPU model stress testing for silent data corruption')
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
    try:
        args.seq_length, args.seed = dimensions(model, args.seq_length, args.seed, smoke=args.smoke)
    except ValueError as exc:
        p.error(str(exc))
    if args.device < 0:
        p.error('Device index must be nonnegative')
    if min(args.duration, args.case_duration) < 1:
        p.error('Durations must be positive')
    return args


def execute(report):
    args, info = report.args, report.info
    spec = MODELS[args.model]
    prepare(spec, args.device, report)
    if args.check_env:
        return 'ENV_OK'
    cases = expand(spec, args.seq_length, args.seed)
    for i in range(len(cases)) if args.smoke else itertools.count():
        left = args.duration - info['measured_s']
        if not args.smoke and left <= 0:
            break
        status = run_case(spec, cases[i % len(cases)], report,
                          seconds=min(args.case_duration, left),
                          smoke=args.smoke, stop_on_error=args.stop_on_error)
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
