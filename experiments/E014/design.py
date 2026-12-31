"""E014 uses the 7 continuous paths/configurations of the pinned baseline as anchors."""
from collections import Counter
import json

NAME = 'E014'
TITLE = '精度与输入分布对照'
# The runner interleaves Dense, Qwen, DS in each round, then drains the longer lists.
ORDER = ('B04 Q01 B12 B10 Q02 B18 '
         'F01 Q03 M01 F05 Q04 M05 F09 Q05 M02 F02 Q06 M06 '
         'F06 M03 F10 M07 F03 M04 F07 M08 F11 F04 F08 F12').split()


CONTROLS = ('B04', 'B10', 'B12', 'B18', 'F09', 'Q01', 'Q02')


def number(i):
    return ORDER[i-1]


def pages(plan):
    return [([ORDER.index(k)+1 for k in keys], title) for keys, title in [
        (CONTROLS, '原 baseline 七组对照（与下表有重叠）'),
        ([f'F{i:02}' for i in range(1, 13)], 'F · Dense FFN 输入'),
        ([f'M{i:02}' for i in range(1, 9)], 'M · DS MLA 输入'),
        ([f'Q{i:02}' for i in range(1, 7)], 'Q · Qwen GMM 上游梯度')]]


def extra_pages(page, cards):
    rows = []
    for c in cards:
        def hits(control):
            subset = [(tag, c['rows'].get(i)) for i, tag in enumerate(ORDER, 1)
                      if (tag in CONTROLS) == control]
            measured = [(k, r) for k, r in subset if r and r['kind'] == 'CASE_DONE']
            hit = [k for k, r in measured if r['case_errors']]
            return [f'{len(measured)}／{len(subset)}',
                    sum(r['case_errors'] for _, r in measured) if measured else '—',
                    len(hit) if measured else '—', ' '.join(hit[:3]) or '—']
        rows.append([c['label'].removeprefix('physical-'), *hits(True), *hits(False)])
    page('原配置与新增配置', '卡 原已测 原异常步 原命中组 原前三组 新已测 新异常步 新命中组 新前三组'.split(), rows,
         '原 7 组含 B04、B10、B12、B18、F09、Q01、Q02。另 23 组为相对 baseline 的新增配置。仅统计已测组的异常步。参考异常、跳过和缺测见总览。')


def configure():
    from sdc_lab import runner
    from sdc_lab.cases import LIBRARY
    from sdc_lab.models import patterns

    def plan(suite):
        return [j.describe() for j in runner.parse(['--model', 'all', '--suite', suite]).plan]

    base = plan('baseline')
    anchors = {n: {k: v for k, v in j.items() if k not in ('slot', 'round')}
               for n, j in enumerate(base, 1) if 'window' in j}
    if sorted(anchors) != [4, 10, 12, 14, 16, 18, 23]:
        raise ValueError('Unexpected baseline')

    # Register only in the isolated export. All model source including patterns is hashed.
    with (LIBRARY.parent/'sdc_lab/models/__init__.py').open('a', encoding='utf-8') as f:
        f.write('\nfrom .patterns import install\ninstall(MODELS)\n')
    patterns.install(runner.MODELS)
    cases = {f'B{n:02}': dict(anchors[n], pattern='normal') for n in (4, 10, 12, 18)}
    for i, dtype in enumerate(('fp16', 'bf16', 'fp32')):
        for k, pattern in enumerate(patterns.PATTERNS, 1):
            cases[f'F{4*i+k:02}'] = dict(anchors[16], precision=dtype, pattern=pattern)
            if i < 2:
                cases[f'M{4*i+k:02}'] = dict(anchors[12], tokens=4096, hidden=8192, window=32,
                                            precision=dtype, pattern=pattern)
    for i, pattern in enumerate(patterns.PATTERNS[:3]):
        for k, n in enumerate((14, 23), 1):
            cases[f'Q{2*i+k:02}'] = dict(anchors[n], pattern=pattern)
    if Counter(ORDER) != Counter(cases.keys()) or len(cases) != 30:
        raise ValueError('Invalid case order')
    for model in runner.MODELS:
        rows = [{k: v for k, v in cases[tag].items() if k != 'model'}
                for tag in ORDER if cases[tag]['model'] == model]
        (LIBRARY/model/'rotation.json').write_text(
            json.dumps(dict(model=model, suite='rotation', rounds=[rows]), indent=2), encoding='utf-8')
    jobs = plan('rotation')
    if [{k: v for k, v in j.items() if k not in ('slot', 'round')} for j in jobs] != [cases[t] for t in ORDER]:
        raise ValueError('Unexpected interleaving')
    return jobs
