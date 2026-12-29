"""Validate single rounds and matched 2-seed × 2-order MLA schedule experiments."""
from collections import Counter

from . import mla_schedule as lab, offline
from .offline import read, require

ROUNDS = {'f1': (2123, False), 'r2': (2136, True), 'r1': (2123, True), 'f2': (2136, False)}
ENV = ('device_name', 'torch', 'torch_npu', 'cann', 'driver')
COMMON = ('steps', 'case', 'profile', 'models', 'code')


def tensor(t, shape, dtype):
    require(t['dtype'] == 'torch.' + dtype and t['shape'] == shape and len(t['stride']) == 2,
            '张量类型或形状不一致')
    offline.check_tensors({'t': {k: v for k, v in t.items() if k != 'stride'}}, ['t'])


def validate(r):
    require(r['case'] in (*lab.CASES, 'all') and type(r['reverse']) is bool
            and type(r['profile']) is bool and r['steps'] > 0 and (not r['profile'] or r['steps'] == 96),
            '执行参数不符')
    require(r['label'] and r['code'] and r['models'] and all(r['env'][k] for k in ENV), '缺少环境或源码信息')
    plan = lab.plan(r['case'], r['reverse'])
    require([(x['case'], x['group']) for x in r['rows']] == plan, '组次不完整或顺序不一致')
    require(r['configs'] == {c: list(lab.CASES[c]) for c, _ in plan}
            and r['configs'].keys() == r['inputs'].keys(), '配置或输入不一致')
    diffs = {}
    for c, (dtype, hidden, _) in r['configs'].items():
        x, w = r['inputs'][c]
        tensor(x, [8192, hidden], dtype)
        tensor(w, [hidden, 576], dtype)
        rows = [row for row in r['rows'] if row['case'] == c]
        for row in rows:
            pair, g, hits = row['pair'], row['group'], row['hits']
            keys = ('kv',) if g == 'A' else lab.KEYS
            arb = [e['pair'] for e in row['events'] if e['kind'] == 'REFERENCE_ARBITRATION']
            require(pair in ('AB', 'AC', 'BC', None) and arb == ([] if pair == 'AB' else [pair]),
                    '参考仲裁记录不符')
            require(row['steps'] == (r['steps'] if pair else 0) and row['errors'] == len(hits)
                    and row['first_step'] == min(map(int, hits), default=None)
                    and all(str(int(i)) == i and 1 <= int(i) <= row['steps'] and
                            values and len(set(values)) == len(values) and set(values) <= set(keys)
                            for i, values in hits.items())
                    and row['keys'] == dict(Counter(k for v in hits.values() for k in v)), '异常记录不符')
            if not pair:
                require('reference' not in row, '跳过组存在参考')
                continue
            require(0 < row['seconds'] and 1 <= row['slots'] <= r['steps'] and
                    sum(row['reuse'].values()) + row['slots'] == r['steps'], '计时或地址统计不完整')
            require(set(row['reference']) == set(keys), '缺少检查点')
            for k, t in row['reference'].items():
                tensor(t, [8192, {'kv_norm': 512, 'rope_input': 64}.get(k, 576)], dtype)
        diffs[c] = lab.disagreements(rows)
    require(diffs == r['disagreements'] and r['status'] == lab.status(r), '参考差异或自检结论不符')
    if r['profile'] and 'timing_error' not in r:
        for c in r['configs']:
            require(set(r['timing'][c]) == {x['group'] for x in r['rows'] if x['case'] == c and x['pair']},
                    '性能采集不完整')


def compatible(a, b):
    require(all(a[k] == b[k] for k in COMMON) and all(a['env'][k] == b['env'][k] for k in ENV),
            '环境、实验代码或计划不匹配')


def pair_reports(ref, target):
    validate(ref)
    validate(target)
    compatible(ref, target)
    require(ref['status'] == 'PASS' and ref['label'] != target['label'], '需要通过自检的独立基准卡')
    require((ref['seed'], ref['reverse']) == (target['seed'], target['reverse']), '种子或顺序不一致')
    inputs = [c for c in ref['inputs'] if ref['inputs'][c] != target['inputs'][c]]
    outputs = {}
    if target['status'] != 'PASS':
        verdict = 'INCONCLUSIVE'
    elif inputs:
        verdict = 'INPUT_MISMATCH'
    else:
        for a, b in zip(ref['rows'], target['rows']):
            keys = [k for k, t in a['reference'].items() if t != b['reference'][k]]
            if keys:
                outputs[a['case'] + '/' + a['group']] = keys
        verdict = 'MISMATCH' if outputs else 'PASS'
    return dict(reference=ref, target=target, comparison=dict(status=verdict, inputs=inputs, outputs=outputs))

def rate(row):
    if not row['steps']:
        return '跳过'
    return f"{row['errors']}/{row['steps']} ({row['errors']/row['steps']:.2%})"


def describe(result):
    ref, t, comparison = (result[k] for k in ('reference', 'target', 'comparison'))
    order = '反序' if t['reverse'] else '正序'
    profile = ' · 独立采集' if t['profile'] else ''
    lines = [f"## seed {t['seed']} · {order} · 每组 {t['steps']} 步{profile}", '',
             f"基准 {ref['label']} {ref['status']}　目标 {t['label']} {t['status']}　横向 {comparison['status']}",
             f"输入差异配置 {comparison['inputs'] or '无'}　横向参考差异 {comparison['outputs'] or '无或未比较'}",
             '', '|配置|组|目标参考|异常步/测量步|首次异常步|异常键及次数|每步 ms|地址数|间隙 μs|批末 μs|',
             '|---|---|---|---|---|---|---|---|---|---|']
    for r in t['rows']:
        c, g = r['case'], r['group']
        timing = t.get('timing', {}).get(c, {}).get(g, {})
        gap = f"{timing['gap_us']:.2f}" if timing else '—'
        end = f"{timing['boundary_us']:.2f}" if 'boundary_us' in timing else '—'
        ms = f"{1000*r['seconds']/r['steps']:.3f}" if r['steps'] else '—'
        keys = ', '.join(f'{k} × {v}' for k, v in r['keys'].items())
        lines.append(f"|{c}|{g}|{r['pair'] or '无法建立'}|{rate(r)}|{r['first_step'] or '—'}|"
                     f"{keys or '—'}|{ms}|{r.get('slots', '—')}|{gap}|{end}|")
    lines.append('')
    for card in (ref, t):
        if 'timing_error' in card:
            lines.append(f"{card['label']} 时间线不可用　{card['timing_error']}")
    for c, diff in t['disagreements'].items():
        if diff:
            lines.append(f'{c} 组间参考出现分歧　{diff}')
    for r in t['rows']:
        if r['events']:
            keys = {k for e in r['events'] for k in e.get('keys', [])}
            keys.update(k for e in r['events'] for v in e.get('mismatches', {}).values() for k in v)
            lines.append(f"{r['case']}/{r['group']} 参考异常键　{', '.join(sorted(keys))}")
    return lines


def references(run):
    return {(x['case'], x['group']): x['reference'] for x in run['rows']}


def aggregate(rounds):
    first = rounds['f1']
    for name, pair in rounds.items():
        for side in ('reference', 'target'):
            r = pair[side]
            compatible(first[side], r)
            require(not r['profile'] and (r['seed'], r['reverse']) == ROUNDS[name] and
                    r['label'] == first[side]['label'] and r['device'] == first[side]['device'],
                    '四轮计划、卡号或标签不符')
            forward = rounds['f' + name[1]][side]
            require(r['inputs'] == forward['inputs'], '同种子正反序操作数不一致')
            if side == 'reference':
                require(references(r) == references(forward), '基准卡同种子正反序参考不一致')
    summary = []
    for c in first['target']['inputs']:
        for g in 'ABCDEF':
            rows = [next(x for x in pair['target']['rows'] if (x['case'], x['group']) == (c, g))
                    for pair in rounds.values()]
            summary.append(dict(case=c, group=g, steps=sum(x['steps'] for x in rows),
                                errors=sum(x['errors'] for x in rows),
                                measured=sum(bool(x['steps']) for x in rows),
                                detected=sum(bool(x['errors']) for x in rows),
                                ref_errors=sum(x['pair'] != 'AB' for x in rows),
                                counts=[x['errors'] if x['steps'] else None for x in rows]))
    # Keep gains and losses separate, with identical seed/order and both groups measured.
    by = {(s['case'], s['group']): s for s in summary}
    for s in summary:
        if s['group'] in 'AB':
            continue
        base = by[s['case'], 'B']
        paired = [(a, b) for a, b in zip(base['counts'], s['counts']) if a is not None and b is not None]
        s.update(paired=len(paired), gained=sum(a == 0 and b > 0 for a, b in paired),
                 lost=sum(a > 0 and b == 0 for a, b in paired))
    return summary


def analyze(reference, target, matrix=False):
    lines = ['# MLA 调度实验 · A 仅作投影对照，B–F 检查同一前向子图', '',
             '基准卡各组自检均通过。目标自检异常时不判横向结果。'
             '同一步多个异常键只算一步。跳过组不计入测量分母。', '']
    if not matrix:
        pair = pair_reports(read(reference/lab.FILE), read(target/lab.FILE))
        return pair, '\n'.join(lines + describe(pair)) + '\n'
    rounds = {name: pair_reports(read(reference/name/lab.FILE), read(target/name/lab.FILE))
              for name in ROUNDS}
    summary = aggregate(rounds)
    if any(p['comparison']['inputs'] for p in rounds.values()):
        lines.extend(['**存在跨卡输入差异，仅列各卡自检记录，不能据此比较两卡。**', ''])
    lines.extend(['|配置|组|2123 正|2136 反|2123 反|2136 正|测量命中轮/可测轮|参考异常轮|异常步/测量步|相对 B 新增/漏掉/配对轮|',
                  '|---|---|---|---|---|---|---|---|---|---|'])
    for s in summary:
        counts = '|'.join('跳过' if x is None else str(x) for x in s['counts'])
        fraction = f"{s['detected']}/{s['measured']}" if s['measured'] else '—'
        delta = f"{s['gained']}/{s['lost']}/{s['paired']}" if s.get('paired') else '—'
        lines.append(f"|{s['case']}|{s['group']}|{counts}|{fraction}|{s['ref_errors']}|{rate(s)}|{delta}|")
    lines.append('')
    lines.append('同轮两组均完成测量时，B 无异常而候选命中记新增，B 命中而候选无异常记漏掉。'
                 '只比较测量阶段，参考异常单列。')
    lines.extend(['', '四轮只描述本卡在这些输入下的复现情况。比较 B/C、D/E 和 E/F 时，同时看首次异常步与漏检轮次。'])
    for pair in rounds.values():
        lines.extend(['', *describe(pair)])
    return dict(rounds=rounds, summary=summary), '\n'.join(lines) + '\n'
