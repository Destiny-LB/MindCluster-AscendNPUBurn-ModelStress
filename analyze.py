"""Summarize matched FFN or MLA experiment reports without torch."""
import argparse
import datetime
import json
from pathlib import Path

from sdc_lab import offline, runner
from sdc_lab.models.projection import FFN_SCALES, SPECS
from sdc_lab.offline import read, require


def summarize(job, events):
    if job['model'] == 'mla_projection':
        params = dict(group=f"M{job['slot']:02d}", hidden=job['hidden'],
                      precision=job['precision'], seed=job['seed'])
    else:
        group, scale, gain = FFN_SCALES[job['profile']]
        params = dict(group=group, scale=scale, dy_gain=gain)
    end, = [e for e in events if e['kind'] in ('CASE_DONE', 'CASE_SKIPPED')]
    skip = end['kind'] == 'CASE_SKIPPED'
    arb = next((e for e in events if e['kind'] == 'REFERENCE_ARBITRATION'), None)
    pair = arb['pair'] if arb else 'AB'
    require((pair is None) == skip, '参考仲裁与跳过记录不一致')
    steps = 0 if skip else end['case_steps']
    errors = 0 if skip else end['case_errors']
    signatures = end.get('error_signatures', [])
    require((skip or steps > 0) and 0 <= errors <= steps and
            sum(s['count'] for s in signatures) == errors, '测量计数不一致')
    keys = {k for s in signatures for k in s['keys']}
    if arb:
        keys.update(k for diff in arb['mismatches'].values() for k in diff)
    keys.update(k for e in events if e['kind'] == 'NONFINITE_REFERENCE' for k in e['keys'])
    details = [e for e in events if e['kind'] == 'DETAIL']
    return dict(**params, profile=job['profile'], pair=pair,
                skipped=skip, steps=steps, errors=errors, rate=errors / steps if steps else None,
                keys=sorted(keys), signatures=signatures, arbitration=arb, details=details,
                first_step=next((e['case_step'] for e in events if e['kind'] == 'MISMATCH'), None))


def load_run(path):
    info = read(path / 'summary.json')
    args = info['args']
    suite = args['suite']
    require(suite in ('ffn_scaling', 'mla_coverage'), '仅支持 ffn_scaling 和 mla_coverage')
    plan = [job.describe() for job in runner.parse(['--suite', suite]).plan]
    require(args['duration'] is None and
            read(path / 'plan.json') == plan and info['planned_cases'] == len(plan),
            f'需要当前 {suite} 单遍计划')
    require(info['status'] in ('PASS', 'MISMATCH', 'UNSTABLE_REFERENCE'), '自检未完成或运行异常')
    buckets = [[] for _ in plan]
    with (path / 'events.jsonl').open(encoding='utf-8-sig') as f:
        for line in f:
            event = offline.load_json(line)
            if 'case' not in event:
                continue
            i = event['case'] - 1
            require(0 <= i < len(plan) and event['cycle'] == 1 and
                    all(event[k] == v for k, v in plan[i].items()), '事件与计划不一致')
            buckets[i].append(event)
    rows = [summarize(job, events) for job, events in zip(plan, buckets)]
    skips = sum(r['skipped'] for r in rows)
    refs = sum(r['pair'] != 'AB' for r in rows)
    errors = sum(r['errors'] for r in rows)
    status = 'UNSTABLE_REFERENCE' if skips else 'MISMATCH' if refs or errors else 'PASS'
    require(info['status'] == status and info['cases'] == len(rows) - skips and
            info['skipped_cases'] == skips and info['reference_errors'] == refs and
            info['errors'] == errors and info['total_errors'] == refs + errors and
            info['steps'] == sum(r['steps'] for r in rows), '汇总与事件计数不一致')
    env = {k: info['env'][k] for k in ('arch', 'python', 'device_name', 'torch', 'torch_npu')}
    env.update({k: info.get('digests', {}).get(k) for k in ('models_sha256', 'driver', 'cann')})
    return dict(path=str(path), run_id=info['run_id'], label=args['label'], status=status, suite=suite,
                smoke=args['smoke'], seconds=args['case_duration'], env=env, rows=rows)


def mla_controls(snapshot):
    rows = {row['slot']: row for entries in snapshot.rows.values() for row in entries}
    diff = {}
    # Sparse pairs and width pairs share dy. The reciprocal pair also shares x.
    for a, b in [(1, 2), (4, 5), (4, 6), (7, 8), (11, 12)]:
        lhs, rhs = rows[a], rows[b]
        changed = {'weight.Wkva'} if a == 11 else {'x', 'weight.Wkva'}
        keys = [k for k, v in lhs['inputs'].items() if (v != rhs['inputs'][k]) != (k in changed)]
        if a == 11:
            keys.extend(k for k, v in lhs['outputs'].items() if (v != rhs['outputs'][k]) != (k == 'dWkva'))
        diff[f'M{a:02d}/M{b:02d}'] = keys
    return diff


def controls(snapshot):
    """Check the experimental design on the known-good card only."""
    if snapshot.suite == 'mla_coverage':
        return mla_controls(snapshot)
    rows = {FFN_SCALES[row['profile']][0]: row
            for entries in snapshot.rows.values() for row in entries}
    out = {k: row['outputs'] for k, row in rows.items()}
    forward = SPECS['ffn_block'].forward
    backward = ('d_gate_up', 'd_norm', 'dWgate_up')
    diff = {a+b: [k for k in keys if out[a][k] != out[b][k]]
            for a, b, keys in [('A', 'O', forward), ('G', 'P', forward),
                               ('A', 'P', backward), ('G', 'O', backward)]}
    # Equality alone would also pass if all five profiles collapsed to one.
    for a, b, changed in [('A', 'O', 'dy'), ('G', 'P', 'dy'),
                          ('A', 'D', 'weight.Wdown'), ('D', 'G', 'weight.Wdown')]:
        lhs, rhs = rows[a]['inputs'], rows[b]['inputs']
        diff.setdefault(a+b, []).extend(k for k in lhs if (lhs[k] != rhs[k]) != (k == changed))
    diff['AG'] = [k for k in ('down', 'dWgate_up') if out['A'][k] == out['G'][k]]
    return diff


def interpret(result):
    if any(result['control_differences'].values()):
        return '基准卡未复现预期对照关系，暂不推断敏感因素。'
    if result['comparison']['status'] == 'INPUT_MISMATCH':
        return '输入或权重不一致，先核对测试条件。'
    hits = {r['group'] for r in result['target']['rows'] if r['errors'] or r['pair'] != 'AB'}
    if result['target']['suite'] == 'mla_coverage':
        if hits:
            return '目标自检异常组 ' + '、'.join(sorted(hits)) + '。参考分歧与测量异常分开统计。'
        return '目标自检未观察到差异。横向结论见上表，单轮结果不能估计故障检出率。'
    if 'G' not in hits:
        return 'G 组自检未复现异常，暂不推断敏感因素。'
    # D is the historical sigma3 control, outside the 2x2 design.
    pattern = hits - {'D'}
    if pattern == {'G', 'O'}:
        return 'G/O 自检异常，优先复核反向梯度幅度及异常检查点是否一致。'
    if pattern == {'G', 'P'}:
        return 'G/P 自检异常，优先复核高幅度激活和权重路径。'
    if pattern == {'G'}:
        return '仅 G 在四组对照中出现自检异常，需复核组合效应。'
    return '多种条件下出现自检异常，无法分离单一敏感因素。'


def analyze(reference, target):
    ref, test = load_run(reference), load_run(target)
    require(ref['suite'] == test['suite'], '两张卡的实验用例集不同')
    require(ref['run_id'] != test['run_id'], '不能把同一份报告作为基准和目标')
    require(not ref['label'] or ref['label'] != test['label'], '请为两张卡指定不同标签')
    require(ref['env'] == test['env'] and all(ref['env'].values()), '运行环境不一致或缺少摘要元数据')
    require(ref['smoke'] == test['smoke'] and (ref['smoke'] or ref['seconds'] == test['seconds']),
            '不能混用不同测量计划')
    require(ref['status'] == 'PASS', '指定基准卡自检未通过，无法作为对照')
    snapshot = offline.Snapshot(reference)
    comparison = (offline.compare(snapshot, offline.Snapshot(target)) if test['status'] == 'PASS'
                  else dict(status='INCONCLUSIVE', compared_cases=0))
    result = dict(reference=ref, target=test, control_differences=controls(snapshot), comparison=comparison)
    result['note'] = interpret(result)
    return result


def measurement(r):
    if r['skipped']:
        return '跳过'
    return f"{r['errors']}/{r['steps']} ({r['rate']:.2%})"


def markdown(result):
    a, b = result['reference'], result['target']
    mode = '冒烟' if a['smoke'] else f"每组 {a['seconds']} 秒"
    mla = a['suite'] == 'mla_coverage'
    title = (f"MLA 十二组 · {mode} · 8192 × H × 576" if mla else
             f"FFN 五组对照 · {mode} · FP32 · seed 2123")
    columns = "精度 / H|分布 / seed" if mla else "激活与权重|dy 倍率"
    lines = [f"# {title}", '',
             f"基准 {a['label']} {a['status']}　目标 {b['label']} {b['status']}", '',
             f'|组|{columns}|基准异常步/总步|目标参考|目标异常步/总步|首次异常步|异常检查点|',
             '|---|---:|---:|---|---|---|---:|---|']
    for ref, r in zip(a['rows'], b['rows']):
        pair = {None: '无法建立', 'AB': 'AB', 'AC': '仲裁 AC', 'BC': '仲裁 BC'}[r['pair']]
        params = (f"{r['precision']} / {r['hidden']}|{r['profile']} / {r['seed']}" if mla else
                  f"{r['scale']:g}|{r['dy_gain']:g}")
        lines.append(f"|{r['group']}|{params}|{measurement(ref)}|{pair}|"
                     f"{measurement(r)}|{r['first_step'] or '—'}|{', '.join(r['keys']) or '—'}|")
    diffs = [p + ' ' + ', '.join(v) for p, v in result['control_differences'].items() if v]
    cmp = result['comparison']
    lines.extend(['', '基准卡组间摘要核对　' + ('，'.join(diffs) if diffs else '符合预期'),
                  '', f"横向比较　{cmp['status']}（{cmp['compared_cases']} 组）", '', result['note'],
                  '', '参考分歧含仲裁恢复和跳过。异常率只统计测量阶段。单轮对照无法定位硬件故障。'])
    for c in cmp.get('cases', []):
        if c['keys']:
            lines.append(f"\n- 横向差异 第 {c['reference_case']} 组 {c['profile']}　{c['status']}　{', '.join(c['keys'])}")
    for r in b['rows']:
        for e in r['details']:
            phase = '参考 AB' if 'pair' in e else f"测量第 {e['case_step']} 步"
            counts = ', '.join(f"{d['key']} × {d['count']}" for d in e['differences'])
            lines.append(f"\n- {r['group']} {phase}　{counts}")
    return '\n'.join(lines) + '\n'


def bridge_run(path):
    from sdc_lab import mla_bridge as bridge
    report = read(path / 'bridge.json')
    rows = report['rows']
    require(report['case'] == bridge.CASE and report['steps'] > 0, '桥接实验计划不符')
    require(''.join(r['group'] for r in rows) == ('AFEDCB' if report['reverse'] else 'ABCDEF'),
            '桥接实验组次不完整')
    require(bridge.check(rows) == report['kv_differences_vs_A'], '同操作数核对结果不符')
    status = 'MISMATCH' if report['kv_differences_vs_A'] else 'PASS'
    for r in rows:
        g = r['group']
        pair = r['pair']
        require(pair == 'native' if g == 'A' else pair in ('AB', 'AC', 'BC', None), '参考状态不符')
        require(r['steps'] == (report['steps'] if pair else 0) and 0 <= r['errors'] <= r['steps'],
                '测量步数不符')
        if pair:
            keys = ['kv'] if g == 'A' else bridge.PARTIAL.get(g, bridge.FULL).KEYS
            require(set(r['reference']) == set(keys), '参考检查点不完整')
        if not pair:
            status = 'UNSTABLE_REFERENCE'
        elif status == 'PASS' and (r['errors'] or pair not in ('native', 'AB')):
            status = 'MISMATCH'
    require(report['status'] == status, '报告未完成或异常计数与状态不一致')
    return report


def check_counts(r, steps, keys, native=False):
    count = r['errors']
    require(r['steps'] == steps and 0 <= count <= steps and r['seconds'] > 0, '测量计数或时间不符')
    require(set(r['keys']) <= set(keys) and all(0 < v <= count for v in r['keys'].values())
            and sum(r['keys'].values()) >= count, '异常键计数不符')
    if native:
        require(1 <= r['first_step'] <= steps if count else r['first_step'] is None, '原生首错步不符')
    else:
        hits = r['hit_steps']
        require(len(hits) == count and hits == sorted(set(hits)) and
                all(1 <= i <= steps for i in hits) and
                r['first_step'] == next(iter(hits), None), '首错步或异常位置不符')


def continuity_run(path):
    from sdc_lab import mla_continuity as lab
    report = read(path / lab.FILE)
    rows = report['rows']
    require(report['case'] == lab.bridge.CASE and report['steps'] > 0 and
            (not report['profile'] or report['steps'] == 96) and
            ''.join(r['group'] for r in rows) == lab.order(report['reverse']), '实验六计划不符')
    a = rows[0]
    require(report['native']['direct'] and report['native']['files'] and report['models']
            and report['code'] and type(report['profile']) is bool, '缺少实验代码或上游标识')
    offline.check_tensors({k: {name: v for name, v in a[k].items() if name != 'stride'}
                           for k in ('left', 'right')}, ('left', 'right'))
    diffs = []
    for r in rows:
        g = r['group']
        require(all(r[k] == a[k] for k in ('left', 'right')), '组间操作数不符')
        require(r['pair'] == 'native' if g == 'A' else r['pair'] in ('AB', 'AC', 'BC', None),
                '参考状态不符')
        if g != 'A':
            arb = [e['pair'] for e in r['events'] if e['kind'] == 'REFERENCE_ARBITRATION']
            require(arb == ([] if r['pair'] == 'AB' else [r['pair']]), '仲裁记录不一致')
        if not r['pair']:
            require(r['steps'] == r['errors'] == 0 and not r['hit_steps'] and not r['keys']
                    and r['first_step'] is None and 'reference' not in r, '跳过组存在测量结果')
            continue
        check_counts(r, report['steps'], lab.bridge.FWD if g == 'E' else ['kv'], g == 'A')
        require(1 <= r['slots'] <= r['steps'] and
                sum(r['reuse'].values()) + r['slots'] == r['steps'], '输出地址复用计数不符')
        keys = lab.bridge.FWD if g in 'DE' else ['kv']
        offline.check_tensors({k: {name: v for name, v in t.items() if name != 'stride'}
                               for k, t in r['reference'].items()}, keys)
        if r['reference']['kv'] != a['reference']['kv']:
            diffs.append(g)
        if g == 'H':
            samples = report['calibration']['samples']
            require(len(samples) == 4, '缺少 H 校准记录')
            for sample, n in zip(samples, (96, 96, 96, 128)):
                check_counts(sample, n, ['kv'])
    if report['profile'] and 'timing_error' not in report:
        require(set(report['timing']) == {r['group'] for r in rows if r['steps']}, '时间线不完整')
    require(report['kv_differences_vs_A'] == diffs and lab.status(report) == report['status'],
            '参考差异或自检状态不一致')
    return report


def schedule_lines(report):
    rows = {r['group']: r for r in report['rows']}
    lines = ['', f"### {report['label']} · 调度记录", '',
             '|组|异常步率|每步 ms|输出地址数|投影间隙 μs|批末间隙 μs|投影时间占比|',
             '|---|---:|---:|---:|---:|---:|---:|']
    for g, r in sorted(rows.items()):
        if not r['steps']:
            lines.append(f'|{g}|跳过|—|—|—|—|—|')
            continue
        t = report.get('timing', {}).get(g)
        gap = f"{t['gap_us']:.2f}" if t else '—'
        end = f"{t['boundary_us']:.2f}" if t and 'boundary_us' in t else '—'
        duty = f"{t['duty']:.3%}" if t else '—'
        lines.append(f"|{g}|{r['errors']/r['steps']:.2%}|{1000*r['seconds']/r['steps']:.3f}|"
                     f"{r['slots']}|{gap}|{end}|{duty}|")
    lines.append('')
    if 'timing_error' in report:
        lines.append(f"时间线不可用　{report['timing_error']}")
    if 'calibration' in report:
        hits = sum(s['errors'] for s in report['calibration']['samples'])
        lines.append(f'H 校准异常 {hits}/416，单独统计。')
    if rows['D']['steps'] and rows['H']['steps']:
        lines.append(f"H 相对 D 的平均周期偏差 {rows['H']['seconds']/rows['D']['seconds']-1:+.2%}。")
    return lines


def analyze_bridge(reference, target, *, continuity=False):
    reader = continuity_run if continuity else bridge_run
    ref, test = reader(reference), reader(target)
    require(ref['status'] == 'PASS' and ref['label'] and test['label'] and ref['label'] != test['label']
            and reference.resolve() != target.resolve(), '需要不同卡的报告且基准必须通过')
    require(all(ref[k] == test[k] for k in ('models', 'case', 'seed', 'steps', 'reverse', 'native')),
            '两卡代码或实验条件不一致')
    if continuity:
        require(ref['profile'] == test['profile'] and ref['code'] == test['code'], '采集模式或实验代码不一致')
    for k in ('device_name', 'torch', 'torch_npu', 'driver', 'cann'):
        require(ref['env'][k] and ref['env'][k] == test['env'][k], '缺少或不匹配的环境信息 ' + k)
    title = '九组调度对照' if continuity else '六组对照'
    if continuity and ref['profile']:
        title += ' · 性能采集，单独统计'
    lines = [f"# MLA {title} · FP16 · seed {ref['seed']} · 每组 {ref['steps']} 步", '',
             f"基准 {ref['label']} {ref['status']}　目标 {test['label']} {test['status']}", '',
             '|组|基准异常/步|目标参考|目标异常/步|首次异常步|测量异常键及次数|参考分歧键|',
             '|---|---|---|---|---|---|---|']
    inputs, outputs = {}, {}
    for a, b in zip(ref['rows'], test['rows']):
        g = a['group']
        diff = [k for k in ('left', 'right', 'raw', 'dy') if a.get(k) != b.get(k)]
        if diff:
            inputs[g] = diff
        if test['status'] == 'PASS' and not diff:
            diff = [k for k, v in a['reference'].items() if v != b['reference'][k]]
            if diff:
                outputs[g] = diff
        keys = ', '.join(f'{k} × {v}' for k, v in b['keys'].items())
        refs = {k for e in b.get('events', []) for keys_ in e.get('mismatches', {}).values() for k in keys_}
        refs.update(k for e in b.get('events', []) if e['kind'] == 'NONFINITE_REFERENCE' for k in e['keys'])
        measured = f"{b['errors']}/{b['steps']}" if b['steps'] else '跳过'
        lines.append(f"|{g}|0/{a['steps']}|{b['pair'] or '无法建立'}|{measured}|"
                     f"{b['first_step'] or '—'}|{keys or '—'}|{', '.join(sorted(refs)) or '—'}|")
    status = ('INCONCLUSIVE' if test['status'] != 'PASS' else 'INPUT_MISMATCH' if inputs else
              'MISMATCH' if outputs else 'PASS')
    span = 'B–I' if continuity else 'B–D'
    groups = 'B–I' if continuity else 'B–F'
    lines.extend(['', f"横向比较　{status}。目标自检异常时只核对输入并保留组内证据。",
                  f"跨卡输入或操作数差异　{inputs or '无'}",
                  f"目标 {span} 与 A 的 kv 参考差异组　{test['kv_differences_vs_A'] or '无可见差异'}",
                  f"A 使用上游单份参考，{groups} 使用独立参考仲裁。跳过组无测量结论。"])
    if continuity:
        lines.extend(schedule_lines(ref) + schedule_lines(test))
        lines.extend(['', 'A 计时包含准备与参考建立。地址数只表示输出虚拟地址复用。',
                      'B/I 观察输出轮换，I/C 观察异步校验，D/H 对照后处理与等待。'
                      '先核实地址数、实际周期和 A/B 是否复现，再解释组间差异。'])
    if outputs:
        lines.append(f"跨卡参考差异　{outputs}")
    if not test['rows'][0]['errors']:
        lines.append("A 未复现异常，无法判断此前的算子异常在哪一步消失。")
    return dict(reference=ref, target=test, comparison=dict(status=status, inputs=inputs, outputs=outputs)), '\n'.join(lines)+'\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--bridge', action='store_true', help='Read paired MLA bridge.json reports')
    mode.add_argument('--continuity', action='store_true', help='Read paired MLA continuity.json reports')
    mode.add_argument('--schedule', action='store_true', help='Read one pair of MLA scheduling or numeric reports')
    mode.add_argument('--schedule-matrix', action='store_true', help='Read four f1/r2/r1/f2 pairs from experiment 7 or 8')
    mode.add_argument('--burst', action='store_true', help='Experiment 9, single device or paired four-round reports')
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--target', required=True, type=Path)
    parser.add_argument('--output', default=Path('results'), type=Path)
    args = parser.parse_args()
    if not args.burst and args.reference is None:
        parser.error('--reference is required except with --burst')
    try:
        if args.burst:
            from sdc_lab import burst_analysis
            result, text = burst_analysis.analyze(args.target, args.reference)
            prefix = 'burst'
        elif args.schedule or args.schedule_matrix:
            from sdc_lab import schedule_analysis
            result, text = schedule_analysis.analyze(args.reference, args.target, args.schedule_matrix)
            prefix = 'schedule_matrix' if args.schedule_matrix else 'schedule'
        elif args.bridge or args.continuity:
            result, text = analyze_bridge(args.reference, args.target, continuity=args.continuity)
            prefix = 'continuity' if args.continuity else 'bridge'
        else:
            result = analyze(args.reference, args.target)
            text = markdown(result)
            prefix = result['reference']['suite'].split('_')[0]
        folder = args.output / datetime.datetime.now(datetime.timezone.utc).strftime(prefix + '_%Y%m%dT%H%M%S_%fZ')
        folder.mkdir(parents=True)
        (folder / 'report.md').write_text(text, encoding='utf-8')
        (folder / 'analysis.json').write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    except offline.INVALID as exc:
        parser.error(str(exc))
    print(text)
    print('Report:', folder.resolve())


if __name__ == '__main__':
    main()
