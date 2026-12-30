"""Single-device, sequential execution of validated multi-model schedules."""
import argparse
import itertools
import json
import sys
import traceback

from .cases import SUITES, dimensions, expand, load_suite, schedule, spec_for
from .digests import DigestWriter
from .execution import prepare, run_case
from .models import MODELS
from .report import Report, now


def parse(argv=None):
    p = argparse.ArgumentParser(
        description='Single-NPU model stress testing for silent data corruption',
        epilog='Offline comparison: main.py --compare --reference DIR --target DIR [DIR ...]')
    p.add_argument('--model', nargs='+', choices=[*sorted(MODELS), 'all'], default=['simplified_qwen'])
    p.add_argument('--list-models', action='store_true', help='List registered models and exit')
    p.add_argument('--suite', choices=SUITES, help='Run a saved suite once unless --duration is set')
    p.add_argument('--round', type=int, help='Select one rotation round (1-based)')
    modes = p.add_mutually_exclusive_group()
    modes.add_argument('--check-env', action='store_true')
    modes.add_argument('--smoke', action='store_true', help='3 measured steps or 3 full projection windows per case')
    modes.add_argument('--list-cases', action='store_true', help='Print one schedule as JSON without a device')
    p.add_argument('--device', type=int, default=0, help='Container logical index')
    p.add_argument('--label', default='', help='Optional host/card label for reporting')
    p.add_argument('--duration', type=int, help='Total measured seconds across all models (manual default 3600)')
    p.add_argument('--case-duration', type=int, help='Seconds per case (30 for saved suites, 60 for manual runs)')
    p.add_argument('--seq-length', type=int, nargs='+')
    p.add_argument('--seed', type=int, nargs='+')
    p.add_argument('--path', choices=sorted({k for spec in MODELS.values()
                                            for k in getattr(spec, 'PATHS', {})}),
                   help='Dense FFN forward or DS MLA KV projection and weight gradient')
    p.add_argument('--hidden', type=int, nargs='+')
    p.add_argument('--precision', nargs='+', help='Projection precision: fp16, bf16, or fp32 (FFN only)')
    p.add_argument('--profile', nargs='+', help='Projection weights: unit or scaled')
    p.add_argument('--window', type=int, nargs='+', help='Consecutive projections')
    p.add_argument('--ffn-width', type=int, nargs='+', help='Dense FFN widths')
    p.add_argument('--attention', nargs='+', help='Dense attention: mha, mqa or explicit')
    p.add_argument('--norm', nargs='+', help='Dense normalization: rmsnorm or layernorm')
    p.add_argument('--experts', type=int, nargs='+', help='Number of routed experts')
    p.add_argument('--expert-width', type=int, nargs='+', help='Routed expert intermediate widths')
    p.add_argument('--q-rank', type=int, nargs='+', help='DS MLA query ranks')
    p.add_argument('--kv-rank', type=int, nargs='+', help='DS MLA key/value ranks')
    p.add_argument('--shared-width', type=int, nargs='+', help='DS shared expert widths')
    p.add_argument('--topk', type=int, nargs='+', help='Experts selected per token')
    p.add_argument('--stop-on-error', action='store_true')
    p.add_argument('--no-digest', action='store_true', help='Skip digest collection for self-check only')
    p.add_argument('--output', default='results')
    args = p.parse_args(argv)
    if args.list_models:
        print('\n'.join(sorted(MODELS)))
        p.exit()
    if 'all' in args.model and args.model != ['all']:
        p.error('Use --model all alone')
    if len(set(args.model)) != len(args.model):
        p.error('Duplicate model')
    args.models = list(MODELS) if args.model == ['all'] else args.model
    args.model = args.models[0] if len(args.models) == 1 else 'multi'
    if args.device < 0:
        p.error('Device index must be nonnegative')
    if args.case_duration is None:
        args.case_duration = 30 if args.suite else 60
    if args.case_duration < 1 or (args.duration is not None and args.duration < 1):
        p.error('Durations must be positive')
    if args.round is not None and args.suite != 'rotation':
        p.error('--round requires --suite rotation')
    keys = ('ffn_width', 'attention', 'norm', 'experts', 'topk', 'expert_width',
            'q_rank', 'kv_rank', 'shared_width', 'hidden', 'precision', 'profile', 'window')
    params = {k: getattr(args, k) for k in keys if getattr(args, k) is not None}
    if args.path:
        params['path'] = [args.path]
    if args.suite and (args.seq_length or args.seed or params):
        p.error('Saved suites cannot be combined with manual model parameters')
    if not args.suite and len(args.models) == 1:
        try:
            args.seq_length, args.seed = dimensions(
                spec_for(MODELS[args.model], args.path), args.seq_length, args.seed, smoke=args.smoke)
        except ValueError as exc:
            p.error(str(exc))
    if not args.suite and args.duration is None:
        args.duration = 3600
    libraries = {}
    for name in args.models:
        spec = MODELS[name]
        try:
            if args.suite:
                libraries[name] = load_suite(name, spec, args.suite)
            else:
                variant = spec_for(spec, args.path)
                libraries[name] = [expand(variant, args.seq_length, args.seed, smoke=args.smoke, **params)]
            if args.round is not None and not 1 <= args.round <= len(libraries[name]):
                raise ValueError('Round must be between 1 and %d' % len(libraries[name]))
        except ValueError as exc:
            p.error('%s: %s' % (name, exc))
    args.plan = schedule(libraries, args.round)
    if args.list_cases:
        print(json.dumps([job.describe() for job in args.plan], indent=2))
        p.exit()
    return args


def execute(report):
    args = report.args
    for name, path in dict.fromkeys((j.model, j.case.params.get('path')) for j in args.plan):
        report.context = dict(model=name)
        if path:
            report.context['path'] = path
        prepare(spec_for(MODELS[name], path), args.device, report)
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
        spec = spec_for(MODELS[job.model], job.case.params.get('path'))
        status = run_case(spec, job.case, report, seconds=seconds,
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
    return 'MISMATCH' if info['total_errors'] else 'PASS'


def main():
    if '--compare' in sys.argv[1:]:
        from .offline import main as compare_main
        return compare_main(sys.argv[1:])
    args = parse()
    keys = {}
    for name in args.models:
        variants = {j.case.params.get('path', 'block'): spec_for(MODELS[name], j.case.params.get('path')).KEYS
                    for j in args.plan if j.model == name}
        keys[name] = next(iter(variants.values())) if len(variants) == 1 else variants
    report = Report(args, keys[args.model] if len(keys) == 1 else keys)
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
    report.event('END', status=status, errors=report.info['errors'],
                 reference_errors=report.info['reference_errors'], skipped_cases=report.info['skipped_cases'],
                 total_errors=report.info['total_errors'])
    return {'ENV_OK': 0, 'PASS': 0, 'MISMATCH': 2, 'UNSTABLE_REFERENCE': 3,
            'INTERRUPTED': 130}.get(status, 1)
