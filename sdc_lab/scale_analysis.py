"""Four-round validation, matching quality and within-window hit analysis for E12/E11."""
import argparse
from collections import Counter, defaultdict
import json
from math import isfinite
from pathlib import Path
from statistics import median

from . import transfer_analysis as old
from .scale_plan import ANCHOR, SHAPES, cases, geometry, plan
from .transfer_analysis import ROUNDS, export, require


def distribution(row):
    """One-based positions. Do not join runs across windows or across rounds."""
    w, steps = row['width'], row['steps']
    hits = sorted(map(int, row['hits']))
    require(steps > 0 and w > 0 and steps % w == 0 and len(set(hits)) == len(hits)
            and all(1 <= i <= steps for i in hits), 'Bad steps')
    pos = Counter((i-1) % w + 1 for i in hits)
    windows = Counter((i-1)//w for i in hits)
    runs = []
    prev = None
    for i in hits:
        if prev == i-1 and (i-1) % w:
            runs[-1] += 1
        else:
            runs.append(1)
        prev = i
    stats = dict(first_position=(hits[0]-1) % w+1 if hits else None, windows=steps//w,
                 hit_windows=len(windows), multi_hit_windows=sum(x > 1 for x in windows.values()),
                 longest=max(runs, default=0), runs=len(runs),
                 run_histogram=json.dumps(dict(sorted(Counter(runs).items()))))
    if w % 4 == 0:
        for q in range(4):
            n = sum(pos[i] for i in range(q*w//4+1, (q+1)*w//4+1))
            stats.update({f'q{q+1}_hits': n, f'q{q+1}_steps': steps//4, f'q{q+1}_rate': 4*n/steps})
    return stats, pos


def timing(values):
    require(len(values) == 3 and all(isfinite(x) and x > 0 for x in values), 'Invalid timing')
    return median(values)


def collect(root):
    env, sig = None, {}
    for tag, expected in ROUNDS.items():
        r = json.loads((root/tag/'scale.json').read_text(encoding='utf-8'))
        setup = [r[k] for k in ('device', 'label', 'code', 'models', 'env', 'steps')]
        require(env is None or setup == env, 'Mixed environment, steps or build')
        env = setup
        require((r['seed'], r['reverse']) == expected and r['steps'] >= 64 and r['steps'] % 64 == 0,
                'Invalid round')
        cpu = r['device'] == 'cpu'
        if not cpu:
            require(r['label'] and r['env'].get('device_name'), 'Missing device identity')
        target = timing(r['anchor_ms'])
        specs = cases(r['reverse'])
        require(len(r['cases']) == len(specs), 'Incomplete case list')
        bad = False
        for c, spec in zip(r['cases'], specs):
            model, t, h, profile = spec
            require(tuple(c[k] for k in ('model', 'tokens', 'hidden', 'profile')) == spec, 'Invalid case')
            require((c['budget'] is None if cpu else isinstance(c['budget'], int) and c['budget'] > 0),
                    'Invalid memory budget')
            g = geometry(model, t, h, cpu, c['budget'])
            require(c['geometry'] == g and 'out' in c['reference'] and c['data']['x']['shape'] == [g['t'], g['h']],
                    'Invalid geometry')
            signature = c['data'], c['reference']
            require(sig.setdefault((spec, r['seed']), signature) == signature, 'Seed reference changed')
            timing(c['calibration_ms'])
            by_width = {min(g['cap'], 16): c['calibration_ms']}
            jobs = plan(g, c['calibration_ms'], target, r['steps'], r['reverse'])
            require(len(c['rows']) == len(jobs), 'Incomplete schedule')
            for row, job in zip(c['rows'], jobs):
                mode, w, steps = job
                require(tuple(row[k] for k in ('mode', 'width', 'steps')) == job and
                        0 < row['seconds'] < float('inf') and row['checkpoints'] == list(c['reference']),
                        'Unexpected schedule')
                hits = row['hits']
                require(row['errors'] == len(hits) and row['first_step'] == min(map(int, hits), default=None)
                        and (0 < row['first_seen_ms'] <= 1000*row['seconds'] if hits else row['first_seen_ms'] is None)
                        and all(str(int(i)) == i and 1 <= int(i) <= steps and keys and
                                set(keys) <= set(row['checkpoints']) for i, keys in hits.items()), 'Invalid hits')
                bad |= bool(hits)
                if mode.startswith('C') or mode in ('time','work'):
                    ms = timing(row['product_ms'])
                    require(by_width.setdefault(w, row['product_ms']) == row['product_ms'], 'Inconsistent timing')
                else:
                    require(row['product_ms'] is None, 'Unexpected timing')
                    ms = None
                ratio = g['flops']*w/(geometry(*ANCHOR, cpu)['flops']*64)
                meta = dict(tag=tag, model=model, profile=profile, tokens=t, hidden=h, actual_t=g['t'],
                            actual_h=g['h'], stage=g['stage'], m=g['m'], k=g['k'], n=g['n'],
                            products=g['products'], gflops=g['flops']/1e9, cap=g['cap'],
                            work_ratio=ratio, product_ms=ms, target_ms=target,
                            time_ratio=ms/target if ms else None)
                yield meta, row
        require(r['status'] == ('MISMATCH' if bad else 'PASS'), 'Invalid status')


def previous(root):
    data, _ = old.collect(root)
    for (model, profile, mode, w), rows in data.items():
        for tag, row in zip(ROUNDS, rows):
            yield dict(tag=tag, model=model, profile=profile, tokens='', hidden=''), row


def contrasts(records):
    """Fixed, pre-defined pairs. Retain all rows, including poor duration matches."""
    index = {(r['tag'], r['model'], r['tokens'], r['hidden'], r['profile'], r['mode']): r
             for r in records}
    for r in records:
        tag, m, t, h, p, mode = (r[k] for k in ('tag','model','tokens','hidden','profile','mode'))
        comparisons = []
        if mode in ('work', 'time') and p == 'stress':
            comparisons.append((mode, (tag, *ANCHOR, 'stress', 'C64')))
        if mode in ('sync16','gap16','C16','C32','B','A'):
            comparisons.append((mode, (tag, m, t, h, p, 'C'+str(min(64, r['cap'])))))
        if mode == 'C64' and p == 'stress':
            if (t, h) == SHAPES[m][0]:
                comparisons.append(('amplitude', (tag, m, t, h, 'model', mode)))
            if (m, t, h) != ANCHOR:
                comparisons.append(('shape', (tag, *ANCHOR, 'stress', mode)))
        for contrast, key in comparisons:
            if key not in index or index[key] is r:
                continue
            base = index[key]
            flops = r['work_ratio']/base['work_ratio']
            duration = r['product_ms']/base['product_ms'] if r['product_ms'] else None
            ratio = {'work': flops, 'time': duration}.get(contrast)
            yield dict(tag=tag, contrast=contrast, model=m, tokens=t, hidden=h, profile=p, mode=mode,
                       width=r['width'], base_model=base['model'], base_tokens=base['tokens'],
                       base_hidden=base['hidden'], base_profile=base['profile'], base_mode=base['mode'],
                       base_width=base['width'], work_ratio=flops, duration_ratio=duration,
                       within_10pct=(.9 <= ratio <= 1.1 if ratio is not None else None),
                       errors=r['errors'], steps=r['steps'], base_errors=base['errors'], base_steps=base['steps'],
                       delta_per_1000=1000*(r['errors']/r['steps']-base['errors']/base['steps']),
                       first_ms=r['first_ms'], base_first_ms=base['first_ms'],
                       step_ms_ratio=r['ms_per_step']/base['ms_per_step'])


def analyze(root, e11=False):
    records, positions = [], []
    groups = defaultdict(list)
    for meta, a in (previous(root) if e11 else collect(root)):
        stats, pos = distribution(a)
        base = {k: meta[k] for k in ('tag', 'model', 'profile', 'tokens', 'hidden')}
        base.update(mode=a['mode'], width=a['width'])
        for i in range(1, a['width']+1):
            positions.append(dict(**base, position=i, hits=pos[i], steps=stats['windows'],
                                  rate=pos[i]/stats['windows']))
        rec = dict(**meta, mode=a['mode'], width=a['width'], steps=a['steps'], errors=a['errors'],
                   out_errors=sum('out' in keys for keys in a['hits'].values()), first_step=a['first_step'],
                   first_ms=a['first_seen_ms'], ms_per_step=1000*a['seconds']/a['steps'],
                   peak_mib=a['peak_mib'], **stats)
        records.append(rec)
        group = (meta['model'], meta['profile'], meta['tokens'], meta['hidden'], a['mode'],
                 a['width'] if e11 or a['mode'] not in ('time','work') else '*')
        groups[group].append(rec)
    # A and width-one controls have no quartile interpretation.
    for rec in records:
        for i in range(1, 5):
            for field in ('hits', 'steps', 'rate'):
                rec.setdefault(f'q{i}_{field}', None)
    prefix = 'e11-' if e11 else ''
    export(root/(prefix+'windows.csv'), records)
    export(root/(prefix+'positions.csv'), positions)
    total = sum(a['steps'] for a in records)
    errors = sum(a['errors'] for a in records)
    lines = ['# 实验十一窗口复核' if e11 else '# 实验十二 规模、连续计算与间隔', '',
             f'四轮共 {len(records):,} 组，{total:,} 步，异常 {errors:,} 步。'
             '首报按主机读到整窗结果计时。连续异常段在窗口边界截断。', '']
    if not e11:
        info = json.loads((root/'f1'/'scale.json').read_text(encoding='utf-8'))
        cpu = info['device'] == 'cpu'
        lines.append('CPU 为缩小图功能验证，表内名义尺寸对应的实际尺寸见逐轮统计。' if cpu else
                     f"设备 {info['label']}（{info['env']['device_name']}），每个固定窗口组每轮 {info['steps']} 步。")
        lines.append('计算量仅计所选乘法，MoE 合并各专家的 token 数。'
                     '时间比使用另测的无间隔乘法段中位耗时，分母是同轮 MLA stress 64 次乘法。'
                     '计时包含主机提交与末端同步。按步结果含完整前向与校验。'
                     'work 和 time 均按实际窗口报告，比例偏离 1 时不能视作精确匹配。')
        lines.append('')
        if not cpu:
            pairs = list(contrasts(records))
            export(root/'pairs.csv', pairs)
            lines.extend(['[同轮配对明细](pairs.csv) 中的时长比以同轮 C64 的另一次实测为基准。'
                          '以下只统计 stress，分母包括未匹配组。', '',
                          '|路径|等计算量 ±10%|等实测时长 ±10%|两种条件各自命中轮次（仅匹配组）|',
                          '|---|---|---|---|'])
            for model in SHAPES:
                parts, caught = [], []
                for mode in ('work','time'):
                    subset = [r for r in pairs if r['model'] == model and r['contrast'] == mode]
                    match = [r for r in subset if r['within_10pct']]
                    parts.append(f'{len(match)}/{len(subset)}')
                    caught.append(f"{sum(bool(r['errors']) for r in match)}/{len(match)}" if match else '—')
                lines.append(f"|{model}|{parts[0]}|{parts[1]}|{' · '.join(caught)}|")
            lines.extend(['', '按形状逐轮计数。重复使用同一个 MLA 基准组，不能将配对数当成独立故障样本数。'])
    if errors:
        lines.extend(['', '## 异常轮明细', '',
                      '|轮次|路径|输入|名义 T×H|调度|宽度|异常/步数|out 异常|首错步|窗内首错位置|首报 ms|命中窗/总窗|',
                      '|---|---|---|---|---|---|---|---|---|---|---|---|'])
        for r in records:
            if r['errors']:
                label = f"{r['tokens']}×{r['hidden']}" if r['tokens'] else '-'
                lines.append(('|{tag}|{model}|{profile}|'+label+'|{mode}|{width}|{errors}/{steps}|{out_errors}|'
                              '{first_step}|{first_position}|{first_ms:.2f}|{hit_windows}/{windows}|').format(**r))
    lines += ['', '## 全部调度', '', '|路径|输入|名义 T×H|调度|实际宽度|异常/步数|命中/轮数|100ms 内命中|Q1/2/3/4 异常|最长连续|ms/步|',
              '|---|---|---|---|---|---|---|---|---|---|---|']
    for (model, p, t, h, mode, _), rows in groups.items():
        n = sum(a['steps'] for a in rows)
        hits = sum(a['errors'] for a in rows)
        count = sum(bool(a['errors']) for a in rows)
        fast = sum(a['first_ms'] is not None and a['first_ms'] <= 100 for a in rows)
        q = '/'.join(str(sum(a[f'q{i}_hits'] for a in rows)) for i in range(1,5)) if rows[0]['width']%4 == 0 else '-'
        widths = ','.join(map(str, sorted({a['width'] for a in rows})))
        shape = f'{t}×{h}' if t else '-'
        lines.append(f'|{model}|{p}|{shape}|{mode}|{widths}|{hits}/{n}|{count}/{len(rows)}|{fast}|{q}|'
                     f"{max(a['longest'] for a in rows)}|{median(a['ms_per_step'] for a in rows):.4f}|")
    lines += ['', f'[逐轮统计]({prefix}windows.csv) · [逐位置曝光和异常]({prefix}positions.csv)']
    (root/(prefix+'windows.md')).write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(len(records), total, errors)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--e11', action='store_true')
    args = parser.parse_args()
    analyze(args.root, args.e11)
