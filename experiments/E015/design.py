"""E015 matched full-Block replay. Loaded in the isolated export only."""
import json

NAME = 'E015'
COLUMN = '套数/窗'
TITLE = '固定数据、输入轮换与权重联合轮换'
# Reserve 100 ms per group for finishing the last complete cycle/window.
TARGET = 29.9
ORDER = []
for r in range(3):
    for i in range(9):
        ORDER.append('ABC'[(r + i//3 + i%3) % 3] + f'{i+1:02}')
    ORDER.append(f'D0{r+1}')


def number(i):
    return ORDER[i-1]


def pages(plan):
    return [([ORDER.index(f'{group}{n:02}')+1 for n in range(1, count+1)], title)
            for group, count, title in [('A', 9, 'A · 固定数据'), ('B', 9, 'B · 轮换输入和梯度'),
                                        ('C', 9, 'C · 同时轮换权重'), ('D', 3, 'D · 连续计算对照')]]


def check_pairs(rows):
    """Check matched operands within one card independently of cross-card equality."""
    by_tag = {number(row['case']): row for row in rows}
    if len(by_tag) != len(ORDER):
        raise ValueError('Incomplete replay digests')

    def unpack(row, n):
        # Replay names gradient dW as d1_dW; upstream maps it to weight.1_dW.
        tensors = {k[3:]: v for k, v in row['inputs'].items() if k.startswith(f'd{n}_')}
        tensors.update({'weight.'+k.split('_', 1)[1][1:]: v for k, v in row['inputs'].items()
                        if k.startswith(f'weight.{n}_')})
        return tensors

    bad = []
    for i in range(1, 10):
        a, b, c = [by_tag[f'{g}{i:02}'] for g in 'ABC']
        fixed = a['inputs']
        weights = {k for k in fixed if k.startswith('weight.')}
        inputs = [unpack(b, n) for n in (1, 2, 3)]
        joint = [unpack(c, n) for n in (1, 2, 3)]
        ok = fixed == inputs[0] == joint[0]
        for x, y in zip(inputs[1:], joint[1:]):
            ok &= fixed.keys() == x.keys() == y.keys()
            ok &= {k for k in fixed if fixed[k] != x[k]} == {'x', 'dy'}
            ok &= {k for k in fixed if x[k] != y[k]} == weights
        for k in weights | {'x', 'dy'}:
            ok &= len({s[k]['sha256'] for s in joint}) == 3
        if not ok:
            bad.append(f'{i:02}')
    return '9／9' if not bad else '复核 ' + ','.join(bad)


def extra_pages(page, cards):
    from sdc_lab import offline
    overview, detail = [], []
    for c in cards:
        label = c['label'].removeprefix('physical-')
        pairs = '—'
        if c['state'] == 'PASS':
            try:
                shot = offline.Snapshot(c['ref'])
                pairs = check_pairs(row for group in shot.rows.values() for row in group)
            except offline.INVALID:
                pairs = '摘要缺项'
        row = [label, pairs]
        for group in 'ABCD':
            measured = [(number(i), e) for i, e in c['rows'].items()
                        if number(i).startswith(group) and e['kind'] == 'CASE_DONE']
            hits = [tag for tag, e in measured if e['case_errors']]
            row.extend([f'{len(hits)}／{len(measured)}' if measured else '—',
                        sum(e['case_errors'] for _, e in measured) if measured else '—'])
            if group not in 'BC':
                continue
            for tag, e in measured:
                if not e['case_errors']:
                    continue
                counts = [0, 0, 0]
                for sig in e['error_signatures']:
                    banks = {k.split('_', 1)[0] for k in sig['keys']}
                    if len(banks) != 1 or not banks <= {'d1', 'd2', 'd3'}:
                        raise ValueError('An iteration must belong to one state')
                    counts[int(banks.pop()[1])-1] += sig['count']
                if sum(counts) != e['case_errors']:
                    raise ValueError('Missing replay error signatures')
                detail.append([label, tag, e['case_steps']//3, *counts, e['case_errors']])
        peak = max((e.get('peak_bytes', 0) for e in c['rows'].values()), default=0)
        overview.append([*row, f'{peak/2**30:.2f}' if peak else '—'])
    page('三路对照与连续计算', '卡 输入配对 A命中 A异常步 B命中 B异常步 C命中 C异常步 D命中 D异常步 峰值GiB'.split(),
         overview, '命中列为异常组数／已测组数。A 固定，B 换输入与梯度，C 同时换权重，D 连续计算。输入配对只核验自检通过的卡，复核项不能用于归因。')
    for n in range(0, len(detail), 10):
        page('轮换数据命中', '卡 编号 每套步数 第1套异常步 第2套异常步 第3套异常步 总异常步'.split(),
             detail[n:n+10], '第 1 套数据与同编号 A 相同。每步只记一次。仅展示 B、C 有测量异常的组。')


def extend(root):
    # This file is exported from a pinned commit. Fail closed on a source change.
    p = root/'execution.py'
    text = p.read_text(encoding='utf-8')
    edits = {
        'def measurements(spec, model, gold, window):': '''def measurements(spec, model, gold, window):
    if hasattr(model, 'measure'):
        yield from model.measure(gold, differences)
        return''',
        "    report.event('INIT')": """    import torch
    from design import TARGET
    torch.npu.reset_peak_memory_stats()
    seconds = TARGET
    report.event('INIT')""",
        "report.event('CASE_DONE', case_steps=steps,": """report.event('CASE_DONE', peak_bytes=torch.npu.max_memory_allocated(),
                 case_steps=steps,""",
    }
    for anchor, change in edits.items():
        if text.count(anchor) != 1:
            raise ValueError(f'Unexpected Block executor at {anchor}')
        text = text.replace(anchor, change)
    p.write_text(text, encoding='utf-8')
    with (root/'models/__init__.py').open('a', encoding='utf-8') as f:
        f.write('\nfrom .replay import install\ninstall(MODELS)\n')


def configure():
    from sdc_lab import runner
    from sdc_lab.cases import LIBRARY
    from sdc_lab.models import replay

    def plan(suite):
        return [j.describe() for j in runner.parse(['--model', 'all', '--suite', suite]).plan]

    base = plan('baseline')

    def pick(n, **changes):
        j = {k: v for k, v in base[n-1].items() if k not in ('round', 'slot')}
        return dict(j, **changes)

    # Dense / Qwen / DS in each row. Keep MoE weight + gradient banks bounded.
    selected = [
        pick(1), pick(2), pick(15, experts=64),
        pick(7, attention='mqa', norm='layernorm'), pick(26), pick(27),
        pick(13, attention='explicit'), pick(20, experts=64), pick(30),
    ]
    controls = [pick(4), pick(12), pick(16, precision='fp16')]
    cases = {f'D{i+1:02}': case for i, case in enumerate(controls)}
    for i, j in enumerate(selected, 1):
        cases[f'A{i:02}'] = j
        cases[f'B{i:02}'] = dict(j, path='inputs', window=replay.STATES)
        cases[f'C{i:02}'] = dict(j, path='joint', window=replay.STATES)

    print(f'E015 target {TARGET} seconds + cycle completion per group, 900 seconds nominal budget')
    extend(LIBRARY.parent/'sdc_lab')
    replay.install(runner.MODELS)
    for model in runner.MODELS:
        rounds = [[{k: v for k, v in cases[tag].items() if k != 'model'}
                   for tag in ORDER[i:i+10] if cases[tag]['model'] == model]
                  for i in (0, 10, 20)]
        (LIBRARY/model/'rotation.json').write_text(
            json.dumps(dict(model=model, suite='rotation', rounds=rounds), indent=2), encoding='utf-8')
    jobs = plan('rotation')
    if [{k: v for k, v in j.items() if k not in ('slot', 'round')} for j in jobs] != [cases[t] for t in ORDER]:
        raise ValueError('Unexpected interleaving')
    return jobs
