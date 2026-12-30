"""Offline, self-contained HTML for reading fault-lab results from a monitor."""
import argparse
from collections import defaultdict
from dataclasses import dataclass, field
from html import escape
from pathlib import Path

from .offline import read, require, load_json
from .transfer_analysis import ROUNDS

DASH = '—'


@dataclass
class Result:
    experiment: str
    device: str
    note: str
    rows: list = field(default_factory=list)
    extra: list = field(default_factory=list)
    comparisons: list = field(default_factory=list)
    paired: bool = False
    checks: list = field(default_factory=list)

    def add(self, path, config, tag, steps, errors, first, keys, pair='AB'):
        require(type(steps) is int and type(errors) is int and 0 <= errors <= steps
                and (steps > 0) == bool(pair), '异常步数、实测步数或参考状态不一致')
        require((not errors and first is None) or (errors and 1 <= first <= steps), '首错步不一致')
        self.rows.append(dict(path=path, config=config, tag=tag, steps=steps, errors=errors,
                              first=first, keys=keys, pair=pair, ref=pair not in ('AB', 'native', '独立')))


def identity(data):
    if data.get('device') == 'cpu':
        return 'CPU 缩小图 · 仅功能验证'
    return ' · '.join(filter(None, (data.get('label') or '未记录卡号', data['env'].get('device_name'))))


def windows(root, e11, match):
    from .scale_analysis import collect, previous, distribution, contrasts
    from .scale_match import validated_rows

    meta = read(root / 'f1' / ('transfer.json' if e11 else 'scale.json'))
    title = 'E011 调度迁移' if e11 else 'E012 时长补测' if match else 'E012 计算规模'
    result = Result(title, identity(meta), 'f1 / r1 用 2123，f2 / r2 用 2136。首报按主机读取整窗计时。')
    if match:
        ratios = []
        for raw, row in validated_rows(root):
            m, tag = row['model'], row['tag']
            config = f"MLA × {row['target']} → 窗 {row['width']}"
            first = raw['first_step']
            keys = ' + '.join(raw['hits'][str(first)]) if first else DASH
            result.add(m, config, tag, row['steps'], row['errors'], first, keys, '独立')
            ratios.append([m, tag, row['target'], row['width'], f"{row['ratio']:.3f}",
                           '是' if row['within_10pct'] else '否', f"{row['errors']}/{row['steps']}"])
        result.extra.append(('补测 · 仅统计补测轮', ['路径', '轮次', '目标', '窗宽', '时长比', '±10%', '异常/步'], ratios))
        return result

    hits, records = [], []
    for m, r in (previous(root) if e11 else collect(root)):
        stats, _ = distribution(r)
        if not e11 and meta['device'] != 'cpu':
            records.append(dict(m, mode=r['mode'], width=r['width'], steps=r['steps'], errors=r['errors'],
                                first_ms=r['first_seen_ms'], ms_per_step=1000*r['seconds']/r['steps']))
        shape = '' if e11 else f" {m['actual_t']}×{m['actual_h']}"
        config = f"{m['profile']}{shape} {r['mode']} / {r['width']}"
        first = r['first_step']
        keys = ' + '.join(r['hits'][str(first)]) if first else DASH
        result.add(m['model'], config, m['tag'], r['steps'], r['errors'], first, keys, '独立')
        if first:
            hits.append([m['model'], config, m['tag'], f"{r['first_seen_ms']:.2f}",
                         stats['first_position'], f"{stats['hit_windows']}/{stats['windows']}", stats['longest']])
    if records:
        pairs = list(contrasts(records))
        summary = []
        for model in dict.fromkeys(x['model'] for x in records):
            counts = [model]
            for mode in ('work', 'time'):
                group = [x for x in pairs if x['model'] == model and x['contrast'] == mode]
                ok = [x for x in group if x['within_10pct']]
                counts.extend([f'{len(ok)}/{len(group)}', sum(bool(x['errors']) for x in ok) if ok else DASH])
            summary.append(counts)
        result.extra.append(('与 MLA C64 配对 · stress · 偏差在 ±10% 内',
                             ['路径', '等计算量/配对', '其中命中组次', '等时长/配对', '其中命中组次'], summary))
    result.extra.append(('异常窗口 · 连续段在窗边界截断',
                         ['路径', '输入 / 调度 / 窗宽', '轮次', '首报 ms', '窗内首错', '命中/总窗', '最长段'], hits))
    return result


def paired(data):
    """Read analyze.py output. Never pool the reference card with the target."""
    rounds = data.get('rounds')
    if rounds is not None:
        require(set(rounds) == set(ROUNDS), '分析报告缺轮次')
        if 'target' not in rounds['f1']:  # E009 also supports a single device.
            rounds = {tag: dict(target=r, reference=data.get('reference', {}).get(tag),
                                comparison=data.get('comparisons', {}).get(tag)) for tag, r in rounds.items()}
    else:
        rounds = {'单轮': data}
    one = next(iter(rounds.values()))
    t, ref = one['target'], one.get('reference')
    if 'suite' in t:
        name = {'mla_coverage': 'E003 MLA', 'ffn_scaling': 'FFN 缩放'}[t['suite']]
    elif isinstance(t['case'], dict):
        name = {6: 'E004 投影对照', 9: 'E006 连续投影'}[len(t['rows'])]
    else:
        name = {'numeric': 'E008 数值覆盖', 'burst': 'E009 连续校验'}.get(t['case'], 'E007 前向调度')
    device = identity(t) + (f" · 基准 {ref['label']}" if ref else '')
    result = Result(name, device, '统计仅含目标卡。参考异常包含仲裁恢复和无法建立参考的组次。')
    result.paired = bool(ref)
    comparisons = []
    for tag, p in rounds.items():
        run, base, comp = p['target'], p.get('reference'), p.get('comparison')
        require(run['label'] == t['label'] and (base or {}).get('label') == (ref or {}).get('label'),
                '混入其他卡的报告')
        comparisons.append([tag, run.get('seed', DASH), base['status'] if base else DASH, run['status'],
                            comp['status'] if comp else '未比较', '有' if comp and comp.get('inputs') else DASH])
        require(run['rows'] and run['status'] in ('PASS', 'MISMATCH', 'UNSTABLE_REFERENCE'),
                '分析数据未完成')
        begin = len(result.rows)
        for row in run['rows']:
            group = row['group']
            config = row.get('case', row.get('profile', group))
            keys = ' + '.join(row['keys']) or DASH
            result.add(group, config, tag, row['steps'], row['errors'], row['first_step'], keys, row['pair'])
        _, errors, refs, skipped = totals(result.rows[begin:])
        # These can fail even when all measured steps agree. They have separate denominators.
        checks = []
        for case, diff in run.get('disagreements', {}).items():
            for key, groups in diff.items():
                checks.append([tag, '组间参考分歧', case, key, ', '.join(groups)])
        for group in run.get('kv_differences_vs_A', []):
            checks.append([tag, '与 A 的参考分歧', group, 'kv', DASH])
        for i, sample in enumerate(run.get('calibration', {}).get('samples', []), 1):
            if sample['errors']:
                checks.append([tag, '校准异常', i, '异常/校准步', f"{sample['errors']}/{sample['steps']}"])
        result.checks.extend(checks)
        status = 'UNSTABLE_REFERENCE' if skipped else 'MISMATCH' if errors or refs or checks else 'PASS'
        require(status == run['status'], '自检状态与组内统计不符')
    result.comparisons = comparisons
    if ref:
        result.note = '仅统计目标卡。横向判定为 ' + ' / '.join(dict.fromkeys(row[4] for row in comparisons))
    if any(data.get('reference_changes', {}).values()):
        result.note = '注意，同种子正反序参考有变化。详见原分析报告。'
    if result.checks:
        result.note += '　另有组间参考或校准差异，详见独立核对页。'
    return result


def single(root):
    s, plan = read(root/'summary.json'), read(root/'plan.json')
    args = s['args']
    require(s['status'] in ('PASS', 'MISMATCH', 'UNSTABLE_REFERENCE') and
            plan and len(plan) == s['planned_cases'], '需要已结束的测量和完整计划')
    timed = not args['smoke'] and args['duration'] is not None
    note = '总时长限制，可能截断或重复用例。' if timed else '单遍计划。'
    result = Result(args['suite'] or 'Block 自定义', identity(dict(s, label=args['label'])),
                    f"{note}计划 {len(plan)} 组，实测 {s['measured_s']:.2f} 秒。")
    details, signatures = [], []
    first = None
    pair = 'AB'
    with (root/'events.jsonl').open(encoding='utf-8-sig') as events:
        for line in events:
            e = load_json(line)
            kind = e['kind']
            if kind == 'END':
                require(e['status'] == s['status'], '结束状态不一致')
                break
            if 'case' not in e:
                continue
            i = len(result.rows)
            job = plan[i % len(plan)]
            require(e['case'] == i+1 and all(e[k] == v for k, v in job.items()), '用例顺序不符')
            if kind == 'REFERENCE_ARBITRATION':
                pair = e['pair']
            elif kind == 'MISMATCH':
                first = e['case_step']
            elif kind == 'DETAIL':
                for d in e['differences']:
                    f = d['first']
                    if f:
                        details.append([i+1, e.get('case_step', '参考'), d['key'], str(f['index']), d['count'],
                                        f['expected_hex'], f['actual_hex'], f['xor']])
            elif kind in ('CASE_DONE', 'CASE_SKIPPED'):
                skip = kind == 'CASE_SKIPPED'
                require(skip == (pair is None), '跳过记录与参考仲裁不符')
                n, errors = (0, 0) if skip else (e['case_steps'], e['case_errors'])
                sig = e.get('error_signatures', [])
                require(sum(x['count'] for x in sig) == errors, '签名计数与异常步数不一致')
                for x in sig:
                    signatures.append([i+1, ' + '.join(x['keys']), x['count'], n])
                config = f"T{job['tokens']} / seed {job['seed']}"
                if 'profile' in job:
                    config += f" / {job['hidden']}×{job['width']} {job['precision']} {job['profile']}"
                elif 'experts' in job:
                    config += f" / E{job['experts']} K{job['topk']} W{job['expert_width']}"
                elif 'ffn_width' in job:
                    config += f" / W{job['ffn_width']}"
                keys = sorted({k for x in sig for k in x['keys']})
                result.add(job['model'].replace('simplified_', ''), config, i+1, n, errors,
                           first, ' + '.join(keys) or DASH, pair)
                first, pair = None, 'AB'
        else:
            raise ValueError('缺少 END 记录')
        require(not events.read().strip(), '结束后存在额外事件')
    steps, errors, refs, skips = totals(result.rows)
    require((timed or len(plan) == len(result.rows)) and
            (len(result.rows)-skips, steps, errors, refs, skips, refs+errors) ==
            tuple(s[k] for k in ('cases','steps','errors','reference_errors','skipped_cases','total_errors'))
            and s['status'] == ('UNSTABLE_REFERENCE' if skips else 'MISMATCH' if errors+refs else 'PASS'),
            '计数与汇总不符或检测提前终止')
    result.extra.extend([('首条差异 · 数值为十六进制', ['序号','步骤','检查点','坐标','元素数','参考','实测','XOR'], details),
                         ('同一步检查点组合', ['序号','检查点组合','异常步','组内实测步'], signatures)])
    return result


def totals(rows):
    return tuple(sum(x[k] for x in rows) for k in ('steps', 'errors', 'ref')) + (
        sum(not x['steps'] for x in rows),)


def load(root, match=False):
    choices = [x for x in ('analysis.json','summary.json','f1/transfer.json','f1/scale.json') if (root/x).is_file()]
    require(len(choices) == 1, '指定单次测量目录、分析目录或一张卡的四轮根目录')
    source = choices[0]
    require(not match or source == 'f1/scale.json', '补测需要实验十二主试验根目录')
    if source == 'analysis.json':
        return paired(read(root/source))
    if source == 'summary.json':
        return single(root)
    return windows(root, source.endswith('transfer.json'), match)


def pages(result):
    groups = defaultdict(list)
    for r in result.rows:
        groups[r['path']].append(r)
    summary = []
    for key, rows in groups.items():
        n, errors, refs, skipped = totals(rows)
        summary.append([key, len(rows)-skipped, f'{n:,}', f'{errors:,}', f'{errors/n:.3%}' if n else DASH,
                        refs, skipped])
    title = '测量总览'
    if result.checks or any(r['errors'] or r['ref'] for r in result.rows):
        title += ' · 发现自检异常'
    else:
        title += ' · 本窗口自检未见异常'
    yield title, ['路径 / 组','已测组次','实测步','异常步','步异常率','参考异常','跳过'], summary
    by_config = defaultdict(list)
    for r in result.rows:
        by_config[r['path'], r['config']].append(r)
    if result.comparisons:
        yield '自检与横向判定', ['轮次', '种子', '基准', '目标', '横向', '输入差异'], result.comparisons
    if result.checks:
        yield '独立核对 · 不计入测量异常步', ['轮次', '类型', '组 / 样本', '检查项', '涉及组或计数'], result.checks
    # One short page for photographing a run with many affected rounds.
    flagged = [r for r in result.rows if r['errors'] or r['ref']]
    if len(flagged) > 6:
        focus = []
        for (path, config), items in by_config.items():
            n, errors, refs, skipped = totals(items)
            if errors or refs:
                hits = sum(bool(r['errors']) for r in items)
                focus.append([path, config, errors, n, f'{hits}/{len(items)-skipped}' if n else DASH, refs])
        focus.sort(key=lambda row: (row[2], row[-1]), reverse=True)
        yield '异常配置 · 按异常步数列前六项', ['路径','配置','异常步','实测步','命中/已测组次','参考异常'], focus[:6]
    if flagged:
        yield '异常组 · 同一步只计一次', ['路径','配置','轮/序号','参考','异常/步','首错步','检查点¹'], [
            [r['path'],r['config'],r['tag'], r['pair'] or '失败',
             f"{r['errors']}/{r['steps']}" if r['steps'] else '跳过', r['first'] or DASH, r['keys']]
            for r in flagged]
    yield from result.extra
    rows = []
    for (path, config), items in by_config.items():
        n, errors, refs, skipped = totals(items)
        hits = sum(bool(x['errors']) for x in items)
        rows.append([path, config, f'{hits}/{len(items)-skipped}' if n else DASH,
                     f'{errors}/{n}' if n else '跳过', refs, skipped])
    if len(rows) > len(summary) or any(path != config for path, config in by_config):
        yield '各配置 · 按实际窗宽或输入分组', ['路径','配置','命中/已测组次','异常/实测步','参考异常','跳过'], rows


def html(value):
    return escape(str(value))


def render(result, commit, phase, role):
    require(result.rows, '无结果')
    require(not result.paired or role == 'target', '双卡分析需选 target 角色')
    steps, errors, refs, skips = totals(result.rows)
    labels = {'ref':'基准', 'target':'目标', 'normal':'正常对照'}
    heading = '  ·  '.join((result.experiment, phase, labels[role]+' '+result.device))
    metrics = [('实测步数', steps), ('测量异常步', errors), ('参考异常组次', refs), ('跳过组次', skips)]
    cards = ''.join(f'<div class="{"alert" if i and n else ""}">{label}<b>{n:,}</b></div>'
                    for i, (label, n) in enumerate(metrics))
    blocks, sections = [], []
    for title, columns, rows in pages(result):
        if not rows:
            continue
        sections.append((len(blocks)+1, title.split(' · ')[0]))
        headers = ''.join(f'<th>{html(c)}</th>' for c in columns)
        for start in range(0, len(rows), 6):
            part = rows[start:start+6]
            table = ''.join('<tr>'+''.join(f'<td>{html(v)}</td>' for v in row)+'</tr>' for row in part)
            span = f'{start+1}–{start+len(part)} / {len(rows)}' if len(rows) > 6 else ''
            note = result.note
            if title.startswith('异常组'):
                note = '¹ E011 / E012 展示首错步的检查点，其余展示组内异常键。首错步从组内第 1 步算起。'
            blocks.append(f'<h1>{html(title)}<small>{span}</small></h1>'
                          f'<table><thead><tr>{headers}</tr></thead><tbody>{table}</tbody></table>'
                          f'<p>{html(note)}</p>')
    options = ''.join(f'<option value="p{i}">{i}　{html(name)}</option>' for i, name in sections)
    body = []
    for i, block in enumerate(blocks, 1):
        body.append(f'<section id="p{i}"><header>{html(heading)}<strong>{i} / {len(blocks)}</strong></header>'
                    f'<aside>{cards}</aside><main>{block}</main>'
                    f'<footer><span>fault-lab　{html(commit)}</span>仅描述本次测量窗口'
                    f'<nav><select aria-label="跳转章节"><option value="">跳转章节</option>{options}</select><a href="#p{max(1,i-1)}">← 上页</a>'
                    f'<a href="#p{min(len(blocks),i+1)}">下页 →</a></nav></footer></section>')
    template = Path(__file__).with_name('photo.html').read_text(encoding='utf-8')
    return template.replace('<!-- pages -->', '\n'.join(body))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, help='测量或分析目录')
    parser.add_argument('--commit', required=True, help='实测提交短哈希或 unknown')
    parser.add_argument('--phase', required=True, help='受托阶段，如 正式')
    parser.add_argument('--role', choices=('ref', 'target', 'normal'), required=True)
    parser.add_argument('--match', action='store_true', help='仅汇总 E012 补测')
    args = parser.parse_args(argv)
    try:
        result = load(args.root, args.match)
        page = render(result, args.commit, args.phase, args.role)
        path = args.root / ('match' if args.match else '.') / 'report.html'
        with path.open('x', encoding='utf-8') as stream:
            stream.write(page)
    except (ValueError, OSError, KeyError, IndexError, TypeError, StopIteration) as exc:
        parser.error(f'未生成新报告，请核对原始证据和目录。{exc}')
    print(path.resolve())


if __name__ == '__main__':
    main()
