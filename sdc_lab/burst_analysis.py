"""Experiment 9: analyze a single device or a matched pair without importing torch."""
from . import mla_schedule as lab, schedule_analysis as sa
from .offline import read, require

BASE = 'b16q2'
BUDGETS = (96, 512, 2100)
TIME_MS = (100, 500)


def load(root):
    reports = {}
    for tag, spec in sa.ROUNDS.items():
        r = read(root / tag / lab.FILE)
        sa.validate(r)
        require(r['case'] == 'burst' and r['steps'] == 2100
                and (r['seed'], r['reverse']) == spec, '实验九正式轮参数不符')
        if reports:
            first = reports['f1']
            sa.compatible(first, r)
            require((r['device'], r['label']) == (first['device'], first['label']), '设备或标签变动')
        reports[tag] = r
    for i in '12':
        f, r = reports['f' + i], reports['r' + i]
        require(f['inputs'] == r['inputs'], '同种子正反序输入不一致')
    return reports


def reference_changes(reports):
    result = {}
    for i in '12':
        f, r = reports['f' + i], reports['r' + i]
        a, b = [{(x['case'], x['group']): x['reference'] for x in run['rows'] if x['pair']}
                for run in (f, r)]
        result[str(f['seed'])] = sorted('/'.join(k) for k in a.keys() & b.keys() if a[k] != b[k])
    return result


def summarize(reports):
    lookup = [{(row['case'], row['group']): row for row in reports[tag]['rows']} for tag in sa.ROUNDS]
    summary = []
    for case, group in lab.plan('burst', False):
        width, depth, ring = lab.BURSTS[group]
        rows = [table[case, group] for table in lookup]
        valid = [r for r in rows if r['steps']]
        paired = [(r, table[case, BASE]) for r, table in zip(rows, lookup)
                  if r['steps'] and table[case, BASE]['steps']]
        steps = sum(r['steps'] for r in valid)
        seconds = sum(r['seconds'] for r in valid)
        positions = sa.batch_positions(rows, width)
        errors = sum(r['errors'] for r in valid)
        # Use average throughput only as an exposure estimate. Checks complete
        # asynchronously, so a first differing step has no host alert timestamp.
        windows = []
        for ms in TIME_MS:
            eligible = [r for r in valid if r['seconds'] * 1000 >= ms]
            hits = sum(r['first_step'] is not None and
                       r['first_step'] * r['seconds'] * 1000 <= ms * r['steps'] for r in eligible)
            windows.append(dict(ms=ms, detected=hits, measured=len(eligible)))
        require(sum(p['steps'] for p in positions) == steps and
                sum(p['errors'] for p in positions) == errors, '批内统计不一致')
        summary.append(dict(
            case=case, group=group, width=width, depth=depth, ring=ring,
            measured=len(valid), steps=steps, seconds=seconds, errors=errors, estimated_windows=windows,
            ref_errors=sum(r['pair'] != 'AB' for r in rows),
            counts=[r['errors'] if r['steps'] else None for r in rows],
            first_steps=[r['first_step'] for r in rows],
            budgets=[sum(r['first_step'] is not None and r['first_step'] <= n for r in valid)
                     for n in BUDGETS],
            out_steps=sum(r['keys'].get('out', 0) for r in valid),
            gained=sum(r['errors'] > 0 and not base['errors'] for r, base in paired),
            lost=sum(not r['errors'] and base['errors'] > 0 for r, base in paired),
            paired=len(paired), positions=positions,
            peak_bytes=max((r['peak_bytes'] for r in valid), default=None),
            slots=[r['slots'] for r in valid],
            reuse_1=sum(r['reuse'].get('1', 0) for r in valid)))
    return summary


def performance(rows):
    lines = ['## 调度与资源', '',
             'b 为动态分配，r 为固定轮换 80 份 KV。q0 为每批同步，其余数字为校验队列深度。'
             '计时含校验，不含参考建立与固定缓冲区预分配。峰值为 PyTorch 分配的设备内存，含固定缓冲区。'
             '地址数是单组累计 KV 虚拟地址数，表中取各轮各输入的范围。', '',
             '|组|实测组次|步/秒|每步 ms|峰值 MiB|地址数范围|相邻步地址相同次数|异常步/实测步|',
             '|---|---|---|---|---|---|---|---|']
    for g in lab.BURSTS:
        data = [s for s in rows if s['group'] == g and s['steps']]
        if not data:
            lines.append(f'|{g}|0|—|—|—|—|—|跳过|')
            continue
        slots = [v for s in data for v in s['slots']]
        peak = max(s['peak_bytes'] for s in data) / 2**20
        total = sum(s['steps'] for s in data)
        rate = total / sum(s['seconds'] for s in data)
        n = sum(s['measured'] for s in data)
        adjacent = sum(s['reuse_1'] for s in data)
        errors = sum(s['errors'] for s in data)
        lines.append(f'|{g}|{n}|{rate:.1f}|{1000/rate:.3f}|{peak:.1f}|{min(slots)}–{max(slots)}|'
                     f'{adjacent}|{errors}/{total}|')
    return lines


def detection(rows):
    lines = ['## 按输入与调度统计', '',
             '每步检查 kv、kv_norm、rope_input、out，多个异常键只计一步。'
             '按每轮前 96、512、2100 个逻辑步统计命中轮数。相对同输入 b16q2 比较新增、漏掉和双方可测轮数。'
             '参考异常含仲裁和跳过，跳过不计入测量分母。', '',
             '100 与 500 ms 两列用该轮平均步耗时估算首错所在时间，只统计运行满对应时长的轮次。'
             '异步校验的实际告警延迟未采集。', '',
             '|输入|组|96/512/2100 命中轮|可测轮|100 ms 估计|500 ms 估计|参考异常轮|四轮首错步|异常步/实测步|out 异常步|新增/漏掉/配对|每步 ms|',
             '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for s in rows:
        first = '/'.join('跳过' if n is None else str(i or '—')
                         for i, n in zip(s['first_steps'], s['counts']))
        costs = f"{1000*s['seconds']/s['steps']:.3f}" if s['steps'] else '—'
        delta = f"{s['gained']}/{s['lost']}/{s['paired']}" if s['group'] != BASE and s['paired'] else '—'
        budgets = '/'.join(map(str, s['budgets'])) if s['measured'] else '—'
        windows = '|'.join(f"{w['detected']}/{w['measured']}" if w['measured'] else '—'
                           for w in s['estimated_windows'])
        lines.append(f"|{s['case']}|{s['group']}|{budgets}|{s['measured']}|{windows}|{s['ref_errors']}|{first}|"
                     f"{sa.rate(s)}|{s['out_steps']}|{delta}|{costs}|")
    lines.extend(['', '## 命中组的批内位置', '', '位置从 1 开始。分母含尾批，全部位置保存在 analysis.json。', ''])
    for s in rows:
        if s['errors']:
            cells = '，'.join(f"第 {p['position']} 位 {p['errors']}/{p['steps']}"
                              for p in s['positions'] if p['errors'])
            lines.append(f"- {s['case']}/{s['group']}　{cells}")
    if not any(s['errors'] for s in rows):
        lines.append('已测组未观察到异常步。正常卡结果仅用于检查一致性和测量开销。')
    return lines


def analyze(target, reference=None):
    reports = load(target)
    changes = reference_changes(reports)
    rows = summarize(reports)
    result = dict(rounds=reports, summary=rows, reference_changes=changes)
    first = reports['f1']
    env = first['env']
    lines = ['# 实验九 · MLA 连续投影与校验', '',
             f"设备 {first['label']}　逻辑号 {first['device']}　{env['device_name']}　"
             f"每组每轮 2100 步　轮次 f1、r2、r1、f2", '',
             f"驱动 {env['driver']}　CANN {env['cann']}　torch {env['torch']}　torch_npu {env['torch_npu']}", '']
    if reference is not None:
        refs = load(reference)
        require(not any(reference_changes(refs).values()), '基准同种子参考不一致')
        result['reference'] = refs
        result['comparisons'] = {k: sa.pair_reports(refs[k], r)['comparison'] for k, r in reports.items()}
        lines.append(f"基准 {refs['f1']['label']}　目标卡自检异常时不作横向判定。")
    else:
        lines.append('单卡自比较，未执行横向比较。')
    for tag, r in reports.items():
        count = sum(bool(x['errors']) for x in r['rows'])
        steps = sum(x['steps'] for x in r['rows'])
        lines.append(f"- {tag}　{r['status']}　{steps} 步　{count} 组命中　参考分歧 "
                     f"{[c for c, v in r['disagreements'].items() if v] or '无'}")
        if reference is not None:
            comp = result['comparisons'][tag]
            lines.append(f"  - 横向 {comp['status']}　输入差异 {comp['inputs'] or '无'}　"
                         f"参考差异 {comp['outputs'] or '无或未比较'}")
    for seed, groups in changes.items():
        if groups:
            lines.append(f'- **同种子正反序参考不同**　{seed}　{groups}')
    lines += ['', *performance(rows), '', *detection(rows)]
    return result, '\n'.join(lines) + '\n'
