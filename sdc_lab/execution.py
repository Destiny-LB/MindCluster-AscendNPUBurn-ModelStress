"""Prepare the selected NPU and execute a deterministic model case."""
from collections import Counter
import os
import platform
import sys
import time

from .compare import differences, mismatch_details, nonfinite_keys


def prepare(spec, device, report):
    env = dict(arch=platform.machine(), python=sys.version.split()[0],
               visible=os.environ.get('ASCEND_RT_VISIBLE_DEVICES'),
               container_devices=os.environ.get('ASCEND_VISIBLE_DEVICES'))
    env.update(spec.setup(device))
    report.info['env'] = env
    report.info['by_model'][report.context['model']]['env'] = env
    report.event('ENV', **env)
    if env['missing_ops']:
        raise RuntimeError('Required torch_npu operators missing: %s' % env['missing_ops'])


def establish_reference(spec, model, report):
    """Choose one complete, finite checkpoint set. Only disagreements require C."""
    a = model.run()
    b = model.run()
    bad_a = nonfinite_keys(spec.KEYS, a)
    bad_b = nonfinite_keys(spec.KEYS, b)
    ab = differences(spec, a, b)
    if not (bad_a or bad_b or ab):
        return a, 'AB'

    # Count the affected case once, even if several checkpoints or pairs disagree.
    report.count_error(reference=True)
    for candidate, invalid in [('A', bad_a), ('B', bad_b)]:
        if invalid:
            report.event('NONFINITE_REFERENCE', candidate=candidate, keys=invalid)
    if ab:
        report.event('REFERENCE_MISMATCH', pair='AB', keys=ab)
        report.event('DETAIL', pair='AB', differences=[
            mismatch_details(spec, k, a[k], b[k]) for k in ab])

    c = model.run()
    bad_c = nonfinite_keys(spec.KEYS, c)
    if bad_c:
        report.event('NONFINITE_REFERENCE', candidate='C', keys=bad_c)
    ac = differences(spec, a, c)
    bc = differences(spec, b, c)
    gold, pair = None, None
    if not (bad_a or bad_c or ac):
        gold, pair = a, 'AC'
    elif not (bad_b or bad_c or bc):
        gold, pair = b, 'BC'
    report.event('REFERENCE_ARBITRATION', pair=pair, mismatches={'AB': ab, 'AC': ac, 'BC': bc})
    return gold, pair


def run_case(spec, case, report, *, seconds, smoke=False, stop_on_error=False):
    """Return a case failure status, or None when the case budget was reached."""
    t, seed = case.tokens, case.seed
    info = report.info
    stats = info['by_model'][report.context['model']]
    report.event('INIT')
    setup_start = time.monotonic()
    model = spec.Model(t, seed, **case.params)
    model.run()
    gold, pair = establish_reference(spec, model, report)
    setup_s = time.monotonic() - setup_start
    if gold is None:
        info['skipped_cases'] += 1
        stats['skipped_cases'] += 1
        report.event('CASE_SKIPPED', reason='UNSTABLE_REFERENCE')
        return 'UNSTABLE_REFERENCE'
    if stop_on_error and pair != 'AB':
        return 'MISMATCH'
    if report.digests is not None:
        report.digests.start(spec, model, gold, pair, report.context)
    metadata = {}
    if hasattr(spec, 'blocks'):
        metadata = dict(parameters=sum(w.numel() for w in model.weights),
                        reference_bytes=sum(v.numel() * v.element_size() for v in gold.values()),
                        loss=gold['loss'].item(), blocks=len(spec.blocks))
    report.event('READY', reference_runs=2 if pair == 'AB' else 3, pair=pair, setup_s=setup_s, **metadata)
    prev = info['measured_s']
    model_prev = stats['measured_s']
    start = time.monotonic()
    tick = start
    steps = case_errors = streak = max_streak = 0
    checkpoint_errors = Counter()
    signatures = Counter()
    while True:
        values = model.run()
        hits = differences(spec, gold, values)
        steps += 1
        info['steps'] += 1
        stats['steps'] += 1
        if hits:
            report.count_error()
            case_errors += 1
            streak += 1
            max_streak = max(max_streak, streak)
            checkpoint_errors.update(hits)
            signatures[tuple(hits)] += 1
            # Only the first measured mismatch pays for tensor copies and event I/O.
            if case_errors == 1:
                pause = time.monotonic()
                info['measured_s'] = prev + (pause - start)
                stats['measured_s'] = model_prev + (pause - start)
                report.event('MISMATCH', keys=hits, case_step=steps, case_elapsed_s=pause - start,
                             measured_s=info['measured_s'])
                report.event('DETAIL', case_step=steps, differences=[
                    mismatch_details(spec, k, gold[k], values[k]) for k in hits])
                if stop_on_error:
                    return 'MISMATCH'
                start += time.monotonic() - pause
        else:
            streak = 0
        del values
        elapsed = time.monotonic() - start
        info['measured_s'] = prev + elapsed
        stats['measured_s'] = model_prev + elapsed
        if (steps >= 3 if smoke else elapsed >= seconds):
            break
        if time.monotonic() - tick >= 15:
            report.event('PROGRESS', case_step=steps, elapsed_s=round(elapsed, 2), errors=info['errors'],
                         case_errors=case_errors, max_error_streak=max_streak,
                         checkpoint_errors=dict(checkpoint_errors))
            tick = time.monotonic()
    info['cases'] += 1
    stats['cases'] += 1
    rates = {}
    if metadata and elapsed > 0:
        rates = dict(tokens_per_s=t * steps / elapsed, blocks_per_s=metadata['blocks'] * steps / elapsed)
    report.event('CASE_DONE', case_steps=steps, case_reference_errors=int(pair != 'AB'),
                 case_errors=case_errors, case_error_rate=case_errors / steps, max_error_streak=max_streak,
                 checkpoint_errors=dict(checkpoint_errors),
                 error_signatures=[dict(keys=list(keys), count=n) for keys, n in signatures.most_common()],
                 elapsed_s=round(elapsed, 3),
                 ms_per_step=round(1000 * elapsed / steps, 3), errors=info['errors'], **rates)
    return None
