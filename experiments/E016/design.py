"""E016 matched full Blocks with a rotating device working set."""
import json

NAME = 'E016'
TITLE = '同值工作集轮换'
COLUMN = '窗'
LIMIT = {'smoke': 600, 'formal': 4800}
CASE_COUNT = 120
# Each panel gets its own fixed control. The first retains the original plan.
PANELS = ((4096, 2123), (2048, 2124), (2048, 2123), (4096, 2124))
FAMILIES = ('dense', 'qwen', 'ds')
# Interleave modes so all three models do not see the same footprint in succession.
MODES = ('A', 'W2', 'X2', 'M8', 'X8', 'W8', 'M16', 'W16', 'X16')
ORDER = []
for panel in range(1, len(PANELS)+1):
    for r in range(3):
        for i in range(3):
            for m, prefix in enumerate('DQS'):
                mode = MODES[3*r + (i+m+panel-1) % 3]
                ORDER.append(f'{prefix}{panel}-{mode}')
        ORDER.append(f'P{3*(panel-1)+r+1:02}')


def number(i):
    return ORDER[i-1]


def matched_groups():
    for panel, (tokens, seed) in enumerate(PANELS, 1):
        for prefix, name in zip('DQS', FAMILIES):
            indices = [ORDER.index(f'{prefix}{panel}-{mode}')+1 for mode in MODES]
            yield indices, f'{name} · T{tokens} · seed {seed}'


def pages(plan):
    controls = list(range(10, CASE_COUNT+1, 10))
    return [*matched_groups(), (controls[:6], '连续计算对照 1/2'), (controls[6:], '连续计算对照 2/2')]


def extend(root):
    p = root/'execution.py'
    text = p.read_text(encoding='utf-8')
    edits = {
        "    report.event('INIT')": """    import torch
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats()
    report.event('INIT')""",
        "    report.event('READY',": """    if hasattr(model, 'prepare_slots'):
        model.prepare_slots(gold)
        torch.npu.synchronize()
    report.event('READY',""",
        "report.event('CASE_DONE', case_steps=steps,": """report.event('CASE_DONE', peak_bytes=torch.npu.max_memory_allocated(),
                 **(model.stats() if hasattr(model, 'prepare_slots') else {}),
                 case_steps=steps,""",
    }
    for anchor, change in edits.items():
        if text.count(anchor) != 1:
            raise ValueError(f'Unexpected Block executor at {anchor}')
        text = text.replace(anchor, change)
    p.write_text(text, encoding='utf-8')
    with (root/'models/__init__.py').open('a', encoding='utf-8') as f:
        f.write('\nfrom .working_set import install\ninstall(MODELS)\n')


def configure():
    from sdc_lab import runner
    from sdc_lab.cases import LIBRARY
    from sdc_lab.models import working_set

    def plan(suite):
        return [j.describe() for j in runner.parse(['--model', 'all', '--suite', suite]).plan]

    base = plan('baseline')

    def pick(n, **changes):
        j = {k: v for k, v in base[n-1].items() if k not in ('round', 'slot')}
        return dict(j, **changes)

    selected = [pick(19), pick(20, experts=64), pick(6, experts=64)]
    if any(j['tokens'] != 4096 or 'path' in j for j in selected):
        raise ValueError('Expected three T4096 full Blocks')
    controls = [pick(4), pick(12), pick(16, precision='fp16')]
    cases = {}
    for panel, (tokens, seed) in enumerate(PANELS, 1):
        for i, case in enumerate(controls, 1):
            cases[f'P{3*(panel-1)+i:02}'] = dict(case, seed=case['seed']+panel-1)
        for prefix, j in zip('DQS', selected):
            for mode in MODES:
                cases[f'{prefix}{panel}-{mode}'] = dict(j, path='residency', mode=mode,
                                                       tokens=tokens, seed=seed)
    if len(cases) != CASE_COUNT or len(ORDER) != CASE_COUNT or set(cases) != set(ORDER):
        raise ValueError('Incomplete working set plan')

    extend(LIBRARY.parent/'sdc_lab')
    working_set.install(runner.MODELS)
    for model in runner.MODELS:
        rounds = [[{k: v for k, v in cases[tag].items() if k != 'model'}
                   for tag in ORDER[i:i+10] if cases[tag]['model'] == model]
                  for i in range(0, CASE_COUNT, 10)]
        (LIBRARY/model/'rotation.json').write_text(
            json.dumps(dict(model=model, suite='rotation', rounds=rounds), indent=2), encoding='utf-8')
    jobs = plan('rotation')
    if [{k: v for k, v in j.items() if k not in ('slot', 'round')} for j in jobs] != [cases[t] for t in ORDER]:
        raise ValueError('Unexpected interleaving')
    return jobs


def audit(card):
    """Only a complete formal sweep is evidence for the requested working set."""
    from sdc_lab import offline
    from sdc_lab.models.working_set import MODES as budgets
    missing = []
    for i, e in card['rows'].items():
        if e['kind'] != 'CASE_DONE' or 'mode' not in e:
            continue
        w, x = e.get('weight_slots', 0), e.get('activation_slots', 0)
        target_w, target_x = budgets[e['mode']]
        steps = e['case_steps']
        if (w < 1 or x < 1 or (w > 1) != bool(target_w) or (x > 1) != bool(target_x)
                or e.get('weights_visited') != min(steps, w)
                or e.get('activations_visited') != min(steps, x)
                or e.get('sweeps') != steps // max(w, x)
                or (card['phase'] == 'formal' and steps < max(w, x))):
            missing.append(number(i))
    if missing:
        return '轮换不完整 ' + ' '.join(missing)
    if card['state'] == 'PASS':
        try:
            snapshot = offline.Snapshot(card['ref'])
            groups = {row['case']: row for rows in snapshot.rows.values() for row in rows}
            for indices, family in matched_groups():
                for key in ('inputs', 'outputs'):
                    if any(groups[i][key] != groups[indices[0]][key] for i in indices[1:]):
                        return family + (' 输入不同' if key == 'inputs' else ' 参考输出不同')
        except offline.INVALID:
            return '摘要缺项'
    return ''


def extra_pages(page, cards):
    rows = []
    for c in cards:
        done = [e for e in c['rows'].values() if e['kind'] == 'CASE_DONE' and 'mode' in e]
        rotating = [e for e in done if e['mode'] != 'A']
        complete = sum(e.get('sweeps', 0) > 0 for e in rotating)
        peak = max((e.get('peak_bytes', 0) for e in done), default=0)
        largest = max((e.get('slot_bytes', 0) for e in done), default=0)
        rows.append([c['label'].removeprefix('physical-'), len(rotating), complete,
                     min((e.get('sweeps', 0) for e in rotating), default='—'),
                     round(largest/2**30, 2) if largest else '—', round(peak/2**30, 2) if peak else '—'])
    page('工作集核对', ['卡','已测轮换组','全部槽位已用组','最少轮数','最大工作集 GiB','分配峰值 GiB'],
         rows, '每卡计划 96 个轮换组。冒烟仅采样。分配峰值为完整 Block 的框架统计。')
