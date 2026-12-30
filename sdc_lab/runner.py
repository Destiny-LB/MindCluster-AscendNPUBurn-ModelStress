"""Single-device, sequential execution of validated multi-model schedules."""
import argparse
import itertools
import json
import sys
import time
import traceback

from .cases import SUITES, dimensions, expand, load_suite, schedule
from .digests import DigestWriter
from .execution import prepare, run_case
from .models import BLOCK_MODELS, MODELS, TRAINING_MODELS
from .report import Report, now


def select_models(p, args):
    """Keep legacy commands reproducible without mixing different training boundaries."""
    names = args.model
    if names and 'all' in names and len(names) != 1:
        p.error('Use --model all alone')
    if names and len(set(names)) != len(names):
        p.error('Duplicate model')
    if args.workload is None:
        legacy = args.suite or (names and any(n in BLOCK_MODELS for n in names))
        args.workload = 'block' if legacy else 'comprehensive'
    block = args.workload == 'block'
    if args.suite and not block:
        p.error('Saved suites require --workload block')
    if names == ['all']:
        names = list(BLOCK_MODELS if block else TRAINING_MODELS)
    elif not names:
        names = ['simplified_qwen3' if block else 'dense']
    incompatible = TRAINING_MODELS if block else BLOCK_MODELS
    if any(n in incompatible for n in names):
        p.error('Select models from a single workload. Use --list-models to see the available groups.')
    args.models = names
    args.model = names[0] if len(names) == 1 else 'multi'


def parse(argv=None):
    p = argparse.ArgumentParser(
        description='Offline training SDC screening on one NPU (fixed weights, full backward)',
        allow_abbrev=False,
        epilog='Offline comparison: main.py --compare --reference DIR --target DIR [DIR ...]')
    p.add_argument('--workload', choices=('comprehensive', 'block'),
                   help='Default: comprehensive (tokens to loss). Legacy suites select block replay.')
    p.add_argument('--model', nargs='+', choices=[*MODELS, 'all'],
                   help='Default dense. all selects all models within the chosen workload.')
    p.add_argument('--list-models', action='store_true', help='List models in the selected workload and exit')
    p.add_argument('--suite', choices=SUITES, help='Run a saved suite once unless --duration is set')
    p.add_argument('--round', type=int, help='Select one rotation round (1-based)')
    modes = p.add_mutually_exclusive_group()
    modes.add_argument('--check-env', action='store_true')
    modes.add_argument('--smoke', action='store_true', help='3 measured steps per selected case')
    p.add_argument('--list-cases', action='store_true', help='Print one schedule as JSON without a device')
    p.add_argument('--device', type=int, default=0, help='Container logical index')
    p.add_argument('--label', default='', help='Optional host/card label for reporting')
    p.add_argument('--duration', type=int, help='Total measured seconds, otherwise one pass (manual block: 3600)')
    p.add_argument('--case-duration', type=int, help='Seconds per case (30 for saved suites, 60 for manual runs)')
    p.add_argument('--seq-length', type=int, nargs='+')
    p.add_argument('--seed', type=int, nargs='+')
    p.add_argument('--ffn-width', type=int, nargs='+', help='Dense FFN widths')
    p.add_argument('--experts', type=int, nargs='+', help='Number of routed experts')
    p.add_argument('--expert-width', type=int, nargs='+', help='Routed expert intermediate widths')
    p.add_argument('--topk', type=int, nargs='+', help='Experts selected per token')
    p.add_argument('--stop-on-error', action='store_true')
    p.add_argument('--no-digest', action='store_true', help='Skip digest collection for self-check only')
    p.add_argument('--output', default='results')
    args = p.parse_args(argv)
    select_models(p, args)
    if args.list_models:
        print('\n'.join(BLOCK_MODELS if args.workload == 'block' else TRAINING_MODELS))
        p.exit()
    if args.device < 0:
        p.error('Device index must be nonnegative')
    if args.case_duration is None:
        args.case_duration = 30 if args.suite else 60
    if args.case_duration < 1 or (args.duration is not None and args.duration < 1):
        p.error('Durations must be positive')
    if args.round is not None and args.suite != 'rotation':
        p.error('--round requires --suite rotation')
    params = {k: getattr(args, k) for k in ('ffn_width', 'experts', 'topk', 'expert_width') if getattr(args, k) is not None}
    if args.suite and (args.seq_length or args.seed or params):
        p.error('Saved suites cannot be combined with manual model parameters')
    if not args.suite and len(args.models) == 1:
        try:
            args.seq_length, args.seed = dimensions(
                MODELS[args.model], args.seq_length, args.seed, smoke=args.smoke)
        except ValueError as exc:
            p.error(str(exc))
    if args.workload == 'block' and not args.suite and args.duration is None:
        args.duration = 3600
    libraries = {}
    for name in args.models:
        spec = MODELS[name]
        try:
            if args.suite:
                libraries[name] = load_suite(name, spec, args.suite)
            else:
                libraries[name] = [expand(spec, args.seq_length, args.seed, smoke=args.smoke, **params)]
            if args.round is not None and not 1 <= args.round <= len(libraries[name]):
                raise ValueError('Round must be between 1 and %d' % len(libraries[name]))
        except ValueError as exc:
            p.error('%s: %s' % (name, exc))
    args.plan = schedule(libraries, args.round)
    if args.workload == 'comprehensive':
        args.training = {n: TRAINING_MODELS[n].describe() for n in args.models if n in TRAINING_MODELS}
    if args.list_cases:
        print(json.dumps([job.describe() for job in args.plan], indent=2))
        p.exit()
    return args


def execute(report):
    args, info = report.args, report.info
    for name in args.models:
        report.context = dict(model=name)
        prepare(MODELS[name], args.device, report)
    if args.check_env:
        return 'ENV_OK'
    if args.no_digest:
        return run_plan(report)
    with DigestWriter(report) as writer:
        report.digests = writer
        return run_plan(report)


def run_plan(report):
    args, info = report.args, report.info
    once = args.smoke or args.duration is None
    jobs = args.plan if once else itertools.cycle(args.plan)
    skipped_in_cycle = 0
    for i, job in enumerate(jobs):
        if i % len(args.plan) == 0:
            skipped_in_cycle = 0
        seconds = args.case_duration
        if not once:
            left = args.duration - info['measured_s']
            if left <= 0:
                break
            seconds = min(seconds, left)
        report.context = dict(job.describe(), cycle=i // len(args.plan) + 1, case=i + 1)
        status = run_case(MODELS[job.model], job.case, report, seconds=seconds,
                          smoke=args.smoke, stop_on_error=args.stop_on_error)
        if report.digests is not None:
            report.digests.finish()
        if status == 'UNSTABLE_REFERENCE' and not args.stop_on_error:
            skipped_in_cycle += 1
            # Skips do not consume the measured-time budget. Never spin on a bad plan.
            if not once and skipped_in_cycle == len(args.plan):
                report.event('NO_MEASURABLE_CASES')
                break
            continue
        if status:
            return status
    if info['skipped_cases']:
        return 'UNSTABLE_REFERENCE'
    if info['total_errors']:
        return 'MISMATCH'
    if args.workload == 'comprehensive' and info['cases'] < len(args.plan):
        report.event('PARTIAL_PLAN', remaining=len(args.plan) - info['cases'])
        return 'PARTIAL'
    return 'PASS'


def main():
    if '--compare' in sys.argv[1:]:
        from .offline import main as compare_main
        return compare_main(sys.argv[1:])
    args = parse()
    keys = {m: MODELS[m].KEYS for m in args.models}
    report = Report(args, keys[args.model] if len(keys) == 1 else keys)
    started = time.monotonic()
    try:
        status = execute(report)
    except KeyboardInterrupt:
        status = 'INTERRUPTED'
    except Exception:
        status = 'RUNTIME_ERROR'
        trace = traceback.format_exc()
        (report.dir / 'error.log').write_text(trace, encoding='utf-8')
        print(trace, file=sys.stderr)
    report.info.update(status=status, end=now(), wall_s=time.monotonic() - started)
    report.event('END', status=status, errors=report.info['errors'],
                 reference_errors=report.info['reference_errors'], skipped_cases=report.info['skipped_cases'],
                 total_errors=report.info['total_errors'])
    return {'ENV_OK': 0, 'PASS': 0, 'MISMATCH': 2, 'UNSTABLE_REFERENCE': 3, 'PARTIAL': 3,
            'INTERRUPTED': 130}.get(status, 1)
