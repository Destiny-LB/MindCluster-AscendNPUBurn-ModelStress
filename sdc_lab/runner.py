"""Single-device, sequential execution of validated multi-model schedules."""
import argparse
import itertools
import json
import sys
import time
import traceback

from .cases import expand, schedule
from .digests import DigestWriter
from .execution import prepare, run_case
from .models import MODELS, SCOPES
from .report import Report, now


def parse(argv=None):
    p = argparse.ArgumentParser(
        description='Offline training SDC screening on one NPU (fixed weights, full backward)',
        allow_abbrev=False,
        epilog='Offline comparison: main.py --compare --reference DIR --target DIR [DIR ...]')
    p.add_argument('--model', dest='models', nargs='+', choices=[*MODELS, 'all'], default=['dense'],
                   help='Default dense. Use all for all three training models.')
    p.add_argument('--list-models', action='store_true', help='List training models and exit')
    p.add_argument('--scope', nargs='+', choices=SCOPES, default=['full'],
                   help='Full next-token training (default), Transformer core, or both in order')
    p.add_argument('--layers', type=int, help='Total layer count (Hybrid repeats linear/sparse pairs)')
    for key in ('x', 'dy'):
        source = p.add_mutually_exclusive_group()
        source.add_argument('--' + key + '-seed', type=int, help='Independent core %s seed' % key)
        source.add_argument('--' + key + '-file', help='Core %s tensor, floating-point .npy [T, H]' % key)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument('--check-env', action='store_true')
    modes.add_argument('--smoke', action='store_true', help='3 measured steps per selected case')
    p.add_argument('--list-cases', action='store_true', help='Print one schedule as JSON without a device')
    p.add_argument('--device', type=int, default=0, help='Container logical index')
    p.add_argument('--label', default='', help='Optional host/card label for reporting')
    p.add_argument('--duration', type=int, help='Total measured seconds, otherwise one pass')
    p.add_argument('--case-duration', type=int, default=60, help='Seconds per case (default 60)')
    p.add_argument('--seq-length', type=int, nargs='+')
    p.add_argument('--seed', type=int, nargs='+')
    p.add_argument('--ffn-width', type=int, nargs='+', help='Dense FFN widths')
    p.add_argument('--experts', type=int, nargs='+', help='Number of routed experts')
    p.add_argument('--expert-width', type=int, nargs='+', help='Intermediate widths of routed and shared experts')
    p.add_argument('--topk', type=int, nargs='+', help='Experts selected per token')
    p.add_argument('--stop-on-error', action='store_true')
    p.add_argument('--no-digest', action='store_true', help='Skip digest collection for self-check only')
    p.add_argument('--output', default='results')
    args = p.parse_args(argv)
    if args.list_models:
        print('\n'.join(MODELS))
        p.exit()
    if args.models == ['all']:
        args.models = list(MODELS)
    elif 'all' in args.models:
        p.error('Use --model all alone')
    if len(set(args.models)) != len(args.models):
        p.error('Duplicate model')
    if len(set(args.scope)) != len(args.scope):
        p.error('Duplicate scope')
    core_seeds = {}
    for key in ('x', 'dy'):
        seed = getattr(args, key + '_seed')
        if getattr(args, key + '_file') is not None or seed is not None:
            core_seeds[key + '_seed'] = seed
    if core_seeds and 'core' not in args.scope:
        p.error('Explicit activations and upstream gradients require --scope core')
    if None in core_seeds.values() and len(set(args.seq_length or [])) > 1:
        p.error('A supplied core tensor requires a single sequence length')
    args.model = args.models[0] if len(args.models) == 1 else 'multi'
    if args.device < 0:
        p.error('Device index must be nonnegative')
    if args.case_duration < 1 or (args.duration is not None and args.duration < 1):
        p.error('Durations must be positive')

    params = {k: getattr(args, k) for k in ('ffn_width', 'experts', 'topk', 'expert_width')
              if getattr(args, k) is not None}
    groups = []
    args.training = {}
    for name in args.models:
        args.training[name] = {}
        try:
            for scope in args.scope:
                spec = MODELS[name].configured(scope, args.layers)
                args.training[name][scope] = spec.describe()
                groups.append(expand(spec, args.seq_length, args.seed, smoke=args.smoke,
                                     core_seeds=core_seeds if scope == 'core' else None, **params))
        except ValueError as exc:
            p.error('%s: %s' % (name, exc))
    args.plan = schedule(groups)
    if args.list_cases:
        print(json.dumps([job.describe() for job in args.plan], indent=2))
        p.exit()
    return args


def load_inputs(args):
    """Read supplied core operands once, before any measured cases."""
    inputs = {}
    for key in ('x', 'dy'):
        path = getattr(args, key + '_file')
        if path is None:
            continue
        import numpy as np
        import torch
        data = np.load(path, mmap_mode='r', allow_pickle=False)
        expected = {(job.tokens, job.spec.shape.hidden) for job in args.plan if job.spec.scope == 'core'}
        if (not isinstance(data, np.ndarray) or data.shape not in expected or len(expected) != 1
                or data.dtype.kind != 'f' or data.dtype.itemsize not in (2, 4, 8)):
            raise ValueError('%s must be a floating-point .npy array of shape %s' % (key, expected))
        inputs[key] = torch.from_numpy(data.astype('float32', order='C')).bfloat16()
        if not inputs[key].isfinite().all().item():
            raise ValueError('Non-finite core input after BF16 conversion: ' + key)
    return inputs


def execute(report):
    args = report.args
    for name in args.models:
        report.context = dict(model=name)
        prepare(MODELS[name], args.device, report)
    if args.check_env:
        return 'ENV_OK'
    for job in args.plan:
        if job.spec is not MODELS[job.model]:
            job.spec.runtime = MODELS[job.model].runtime
    report.core_inputs = load_inputs(args)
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
        status = run_case(job.spec, job, report, seconds=seconds,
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
    if info['cases'] < len(args.plan):
        report.event('PARTIAL_PLAN', remaining=len(args.plan) - info['cases'])
        return 'PARTIAL'
    return 'PASS'


def main():
    if '--compare' in sys.argv[1:]:
        from .offline import main as compare_main
        return compare_main(sys.argv[1:])
    args = parse()
    report = Report(args)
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
