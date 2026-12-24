"""Prepare the selected NPU and execute a deterministic model case."""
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


def run_case(spec, case, report, *, seconds, smoke=False, stop_on_error=False):
    """Return a terminal failure status, or None when the case budget was reached."""
    t, seed = case.tokens, case.seed
    info = report.info
    stats = info['by_model'][report.context['model']]
    errors_before = info['errors']
    report.event('INIT')
    model = spec.Model(t, seed, **case.params)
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
    model_prev = stats['measured_s']
    start = time.monotonic()
    tick = start
    steps = 0
    while True:
        values = model.run()
        hits = differences(spec, gold, values)
        steps += 1
        info['steps'] += 1
        stats['steps'] += 1
        elapsed = time.monotonic() - start
        info['measured_s'] = prev + elapsed
        stats['measured_s'] = model_prev + elapsed
        if hits:
            info['errors'] += 1
            stats['errors'] += 1
            report.event('MISMATCH', keys=hits, case_step=steps)
            pause = time.monotonic()
            report.event('DETAIL', differences=[mismatch_details(spec, k, gold[k], values[k]) for k in hits])
            retries = []
            for _ in range(3):
                retries.append(differences(spec, gold, model.run()))
            report.event('RECHECK', mismatches=retries)
            if stop_on_error or all(retries):
                return 'MISMATCH'
            start += time.monotonic() - pause
        del values
        elapsed = time.monotonic() - start
        info['measured_s'] = prev + elapsed
        stats['measured_s'] = model_prev + elapsed
        if (steps >= 3 if smoke else elapsed >= seconds):
            break
        if time.monotonic() - tick >= 15:
            report.event('PROGRESS', case_step=steps, elapsed_s=round(elapsed, 2), errors=info['errors'])
            tick = time.monotonic()
    info['cases'] += 1
    stats['cases'] += 1
    report.event('CASE_DONE', case_steps=steps, case_errors=info['errors'] - errors_before, elapsed_s=round(elapsed, 3),
                 ms_per_step=round(1000 * elapsed / steps, 3), errors=info['errors'])
    return None
