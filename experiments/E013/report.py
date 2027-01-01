"""Offline photo report. Use the prepared Block runner's digest comparator."""
import argparse
from html import escape
import json
from pathlib import Path

from sdc_lab import offline
import design
from design import NAME, TITLE, number, pages

HERE = Path(__file__).resolve().parent


def describe(j):
    family = j['model'].removeprefix('simplified_')
    if 'experts' in j:
        shape = f"E{j['experts']} K{j['topk']} W{j['expert_width']}"
    elif 'precision' in j:
        shape = f"H{j['hidden']} {j['precision']} {j['profile']}"
    else:
        shape = f"{j['attention']} {j['norm']} W{j['ffn_width']}"
    if 'kv_rank' in j:
        shape += f" Q{j['q_rank']} KV{j['kv_rank']} S{j['shared_width']}"
    if 'pattern' in j:
        shape += ' ' + j['pattern']
    return f"{family} {j.get('path', 'block')} · T{j['tokens']} {shape} · seed {j['seed']}"


def load(root, role, meta):
    run = offline.read(root/'run.json')
    if run['role'] != role or run['commit'] != meta['commit']:
        raise ValueError(f'{root}: wrong role or commit')
    rc = offline.read(root/'exit.json') if (root/'exit.json').is_file() else None
    result = dict(run, state='TIMEOUT' if rc == 124 else 'INCOMPLETE',
                  cross='—', rows={}, mismatch=[], ref=None, first=[])
    paths = list(root.glob('*/summary.json'))
    if len(paths) != 1:
        return result
    d = paths[0].parent
    s = offline.read(paths[0])
    if offline.read(d/'plan.json') != meta['plan'] or s['args']['label'] != run['label']:
        raise ValueError(f'{root}: plan or card differs')
    smoke = run['phase'] == 'smoke'
    if smoke != s['args']['smoke'] or s['args']['case_duration'] != meta['seconds']:
        raise ValueError(f'{root}: phase or time differs')
    if not (d/'events.jsonl').is_file():
        return result
    result['ref'] = d
    result['summary'] = s
    rows = result['rows']
    ended = False
    with (d/'events.jsonl').open(encoding='utf-8') as f:
        for line in f:
            if not line.endswith('\n'):
                break
            e = json.loads(line)
            if e['kind'] == 'END':
                ended = e['status'] == s['status']
                break
            if e['kind'] == 'DETAIL':
                for diff in e['differences']:
                    first = diff.get('first')
                    if first:
                        result['first'].append([number(e['case']), e.get('case_step', '参考'),
                            diff['key'], diff['count'], first['index'], first['expected_hex'],
                            first['actual_hex'], first['xor']])
            if e['kind'] not in ('CASE_DONE', 'CASE_SKIPPED'):
                continue
            i = e['case']
            j = meta['plan'][i-1]
            if i != len(rows)+1 or not all(e[k] == v for k, v in j.items()):
                raise ValueError(f'{root}: unexpected case {i}')
            if e['kind'] == 'CASE_DONE':
                if e['case_steps'] < 1 or e['case_steps'] % j.get('window', 1):
                    return result
                if smoke and e['case_steps'] != 3*j.get('window', 1):
                    return result
                if not smoke and e['elapsed_s'] < getattr(design, 'TARGET', meta['seconds']):
                    return result
            rows[i] = e
    valid = {0: 'PASS', 2: 'MISMATCH', 3: 'UNSTABLE_REFERENCE'}
    if ended and rc in valid and valid[rc] == s['status']:
        result['state'] = s['status']
        if rc == 0 and (s['cases'] != len(rows) or len(rows) != len(meta['plan']) or
                        any(s[k] for k in ('total_errors', 'errors', 'reference_errors', 'skipped_cases')) or
                        s['steps'] != sum(e.get('case_steps', 0) for e in rows.values()) or
                        any(e.get('case_errors') != 0 or e.get('case_reference_errors') != 0 for e in rows.values())):
            result['state'] = 'INCOMPLETE'
    elif s['status'] == 'RUNTIME_ERROR':
        result['state'] = 'RUNTIME_ERROR'
    return result


def compare(ref, targets):
    for card in targets:
        if ref is None:
            card['cross'] = '未执行'
            card['comparison'] = dict(status='NOT_RUN', reason='NO_REFERENCE', compared_cases=0,
                                      target_label=card['label'], self_status=card['state'])
            continue
        if ref['state'] != 'PASS' or card['state'] != 'PASS':
            card['cross'] = 'INCONCLUSIVE'
            continue
        check = offline.evaluate(ref['ref'], [card['ref']])
        card['cross'] = check['status']
        card['comparison'] = check
        card['mismatch'] = [number(c['target_case']) for t in check['targets']
                            for c in t.get('cases', []) if c['status'] != 'PASS']


def cell(row):
    if not row:
        return '—'
    if row['kind'] == 'CASE_SKIPPED':
        return '跳过'
    return ('R·' if row['case_reference_errors'] else '') + f"{row['case_errors']:,}/{row['case_steps']:,}"


def table(head, data):
    def tr(values, tag):
        return '<tr>'+''.join(f'<{tag}>{escape(str(x))}</{tag}>' for x in values)+'</tr>'
    return '<table><thead>'+tr(head, 'th')+'</thead><tbody>'+''.join(tr(r, 'td') for r in data)+'</tbody></table>'


def render(meta, cards):
    has_ref = cards[0]['role'] == 'ref'
    reference = f"金标 {cards[0]['label']}" if has_ref else '无金标 · 仅自检 · 横向比较未执行'
    html = ['''<!doctype html><html lang="zh-CN"><meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>'''+escape(NAME+' · '+TITLE)+'''</title><style>
body{font:600 clamp(14px,1.16vw,19px)/1.35 system-ui,"Microsoft YaHei";margin:0;background:#172d42;color:#122f46}
section{padding:2vw;margin:1em auto;background:#f7fafb;max-width:1650px;overflow:auto;break-after:page}
table{width:100%;white-space:nowrap;border-collapse:collapse}th,td{text-align:center;padding:.55em .38em}
th{color:white;background:#17425d}tr:nth-child(even){background:#e0edf2}b{color:#ad392d}
h2{margin:0 0 .6em}small{color:#166857}a{color:#146184}td.hit{background:#ffdbcb;color:#922b19}
</style>''']
    def page(title, head, rows, note):
        html.append('<section><h2>'+escape(NAME)+'　'+escape(title)+'</h2><small>'+
                    escape(f"{meta['commit']} · Block {meta['block'][:7]} · {cards[0]['phase']} · {reference}")+
                    '</small>'+table(head, rows)+'<p>'+escape(note)+'</p></section>')
    labels = [c['label'].removeprefix('physical-') for c in cards]
    summary = []
    for label, c in zip(labels, cards):
        s = c.get('summary', {})
        hits = [number(i) for i, e in c['rows'].items() if e.get('case_errors')]
        values = [s.get(k, '—') for k in ('cases','steps','errors','reference_errors','skipped_cases')]
        summary.append([label, c['state'], *values, len(meta['plan'])-len(c['rows']),
                        round(s.get('measured_s', 0), 1), c['cross'], ' '.join(hits[:3]) or '—'])
    page('总览', '卡 自检 已测 步数 异常步 参考异常 跳过 未完成 有效秒 横向 前三命中'.split(), summary,
         '首行为金标。参考异常与测量差异单列。横向只比较完整自检通过的输入和参考摘要。— 表示无记录或未比较。'
         if has_ref else '全部为目标卡。参考异常指卡内参考计算异常。自检 PASS 仅表示测量期间未观察到差异，无法排除稳定重复的错误。')
    if hasattr(design, 'extra_pages'):
        design.extra_pages(page, cards)
    for indices, title in pages(meta['plan']):
        rows = []
        for i in indices:
            j = meta['plan'][i-1]
            path = j.get('path', j['model'][11:])
            if path in ('inputs', 'joint'):
                path = j['model'].removeprefix('simplified_')
            if 'pattern' in j:
                path += ' ' + j.get('precision', 'bf16') + ' ' + j['pattern']
            rows.append([number(i), path, j['tokens'], j.get('window', '—'),
                         *[cell(c['rows'].get(i)) for c in cards]])
        page(title, ['编号','路径','T',getattr(design, 'COLUMN', '窗'),*labels], rows,
             '各卡单元格为异常步 / 测量步。R 表示参考仲裁。跳过和未完成不能算作通过。')
    details = []
    for label, c in zip(labels, cards):
        for i, e in c['rows'].items():
            if e.get('case_errors') or e.get('case_reference_errors') or e['kind']=='CASE_SKIPPED':
                keys = ', '.join(e.get('checkpoint_errors', {}))[:70]
                details.append([label, number(i), cell(e), keys or '参考异常'])
        if c['mismatch']:
            details.append([label, '摘要', c['cross'], ' '.join(c['mismatch'])])
    for k in range(0, len(details), 10):
        page('异常位置', ['卡','编号','异常步 / 步数','检查点或差异编号'], details[k:k+10],
             '检查点列表最多显示 70 字符。详细位差和首错位置保留在原始事件文件。')
    first = [[label, *row] for label, card in zip(labels, cards) for row in card['first']]
    for k in range(0, len(first), 10):
        page('首错样本', '卡 编号 组内步 检查点 差异元素 首个索引 期望值 实际值 XOR'.split(), first[k:k+10],
             '各组首次测量差异或参考 AB 差异。数值为十六进制。多检查点可属于同一步。')
    for i in (1, 11, 21):
        page('参数表', ['编号','计算配置','窗口'], [[number(n), describe(j), j.get('window', '—')]
             for n,j in enumerate(meta['plan'][i-1:i+9], i)], '不同路径的单步计算量不同。')
    return ''.join(html)+'''<script>
for(const cell of document.querySelectorAll('td')){
 if(/^(MISMATCH|UNSTABLE_REFERENCE|R·|跳过|TIMEOUT|INCOMPLETE|RUNTIME_ERROR|INPUT_MISMATCH|INCOMPATIBLE|[1-9][0-9,]*[/][0-9,]+$)/.test(cell.textContent))cell.className='hit';
}
const pages=[...document.querySelectorAll('section')];
document.onkeydown=e=>{
 const i=pages.reduce((n,t,j)=>Math.abs(t.getBoundingClientRect().top)<Math.abs(pages[n].getBoundingClientRect().top)?j:n,0);
 const j={ArrowRight:i+1,ArrowLeft:i-1,Home:0}[e.key];
 if(pages[j]){e.preventDefault();pages[j].scrollIntoView()}
}
</script></html>'''


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ref', type=Path, help='Known-good reference run. Omit for self-check reports only.')
    p.add_argument('--targets', nargs='+', type=Path, default=[], help='One or more target runs')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    meta = offline.read(HERE/f'{NAME}.json')
    if args.ref is None and not args.targets:
        p.error('Provide --targets or --ref')
    ref = load(args.ref, 'ref', meta) if args.ref is not None else None
    targets = [load(d, 'target', meta) for d in args.targets]
    cards = ([ref] if ref is not None else []) + targets
    if len({c['label'] for c in cards}) != len(cards):
        p.error('Duplicate card labels')
    if len({c['phase'] for c in cards}) != 1:
        p.error('Mixed phases')
    compare(ref, targets)
    args.out.mkdir(parents=True)
    (args.out/'report.html').write_text(render(meta,cards), encoding='utf-8')
    (args.out/'compare.json').write_text(json.dumps([c.get('comparison') for c in targets], indent=2), encoding='utf-8')
    if ref is None:
        print('No reference: self-check only, cross-card comparison NOT_RUN')
    for c in cards:
        print(c['label'], c['state'], c['cross'])


if __name__ == '__main__':
    main()
