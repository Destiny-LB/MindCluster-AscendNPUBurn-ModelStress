import json
from pathlib import Path

NAME = 'E013'
TITLE = '增量与窗口对照'


def number(i):
    return f'I{i:02}' if i <= 10 else f'W{i-10:02}'


def pages(plan):
    windows = sorted(range(11, 31), key=lambda i: (plan[i-1]['path'], plan[i-1]['window']))
    return [(range(1, 11), 'I · 新增配置'), (windows[:10], 'W · 窗口对照 1/2'),
            (windows[10:], 'W · 窗口对照 2/2')]


# One-based positions in the pinned all-model rotation and baseline.
INCREMENT = [(3, 31), (3, 59), (1, 52), (2, 19), (1, 49), (2, 48),
             (3, 11), (2, 12), (3, 23), (3, 24)]
# Each path retains one baseline shape, dtype, profile and seed. Vary window order.
SWEEPS = [(4, (1, 8, 16, 32, 64)), (12, (64, 32, 16, 8, 1)),
          (14, (16, 64, 8, 32, 1)), (23, (1, 32, 8, 64, 16))]


def configure():
    from sdc_lab import runner
    from sdc_lab.cases import LIBRARY

    def plan(name):
        return [j.describe() for j in runner.parse(['--model', 'all', '--suite', name]).plan]

    baseline, rotation = plan('baseline'), plan('rotation')

    def config(j):
        return {k: v for k, v in j.items() if k not in ('round', 'slot')}

    def params(j):
        return {k: v for k, v in config(j).items() if k != 'model'}

    inc = [rotation[(r-1)*60+i-1] for r, i in INCREMENT]
    win = [dict(baseline[i-1], window=w) for i, sizes in SWEEPS for w in sizes]
    if len(baseline) != 54 or len(rotation) != 180 or any(
            config(j) in map(config, baseline) for j in inc):
        raise ValueError('Unexpected source plans')
    # Reuse rotation parsing and validation in the export only. Round 1 = I, round 2 = W.
    for model in runner.MODELS:
        rounds = [[params(j) for j in part if j['model'] == model] for part in (inc, win)]
        (LIBRARY / model / 'rotation.json').write_text(
            json.dumps(dict(model=model, suite='rotation', rounds=rounds), indent=2), encoding='utf-8')
    jobs = plan('rotation')
    if len(jobs) != 30 or list(map(config, jobs[:10])) != list(map(config, inc)):
        raise ValueError('Unexpected interleaving')
    return jobs
