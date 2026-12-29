"""Validate the four rounds of experiment 11 and report actual host detection latencies."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

ROUNDS = {'f1': (2123, False), 'r2': (2136, True), 'r1': (2123, True), 'f2': (2136, False)}
MODELS = ('MLA', 'Dense', 'FFN', 'Attention', 'MoE')
JOBS = [('A', 1)] + [(m, w) for w in (1, 16, 32, 64) for m in 'BCD']


def require(test, why):
    if not test:
        raise ValueError(why)


def validate(r, tag):
    require((r['seed'], r['reverse']) == ROUNDS[tag], 'Wrong round ' + tag)
    order = [(m, p) for m in MODELS for p in ('model', 'stress')]
    direction = -1 if r['reverse'] else 1
    require([(c['model'], c['profile']) for c in r['cases']] == order[::direction], 'Case order')
    require(r['steps'] > 0 and r['steps'] % 64 == 0, 'Incomplete windows')
    bad = False
    for c in r['cases']:
        rows = c['rows']
        require([(a['mode'], a['width']) for a in rows] == JOBS[::direction], 'Incomplete schedule')
        for a in rows:
            require(a['steps'] == r['steps'] and a['seconds'] > 0 and
                    set(a['checkpoints']) == set(c['reference']) and 'out' in c['reference'], 'Invalid row')
            hits = a['hits']
            bad |= bool(hits)
            require(a['errors'] == len(hits) and a['first_step'] == min(map(int, hits), default=None)
                    and (0 < a['first_seen_ms'] <= a['seconds']*1000 if hits else a['first_seen_ms'] is None)
                    and all(0 < int(k) <= r['steps'] and keys and set(keys) <= set(a['checkpoints'])
                            for k, keys in hits.items()), 'Invalid hit evidence')
    require(r['status'] == ('MISMATCH' if bad else 'PASS'), 'Status mismatch')


def collect(root):
    data = defaultdict(list)
    signatures = {}
    env = None
    for tag in ROUNDS:
        r = json.loads((root/tag/'transfer.json').read_text(encoding='utf-8'))
        validate(r, tag)
        setup = [r[k] for k in ('device', 'label', 'code', 'models', 'env', 'steps')]
        require(env is None or env == setup, 'Mixed code, device, environment or steps')
        env = setup
        for c in r['cases']:
            key = c['model'], c['profile']
            sig = [c[k] for k in ('data', 'reference', 'last_reference')]
            require(signatures.setdefault((r['seed'], key), sig) == sig, 'Seed reference changed')
            for a in c['rows']:
                data[key + (a['mode'], a['width'])].append(a)
    return data, env


def export(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def analyze(root):
    data, env = collect(root)
    table = []
    for (model, profile, mode, width), rows in data.items():
        steps = sum(a['steps'] for a in rows)
        hits = [keys for a in rows for keys in a['hits'].values()]
        peak = max((r['peak_mib'] for r in rows if r['peak_mib'] is not None), default=None)
        row = dict(model=model, profile=profile, mode=mode, width=width, steps=steps,
                   errors=len(hits), out_errors=sum('out' in keys for keys in hits),
                   hit_rounds=sum(bool(a['hits']) for a in rows),
                   ms_per_step=round(sum(a['seconds'] for a in rows)*1000/steps, 5), peak_mib=peak)
        for ms in (100, 500):
            eligible = [a for a in rows if a['seconds']*1000 >= ms or
                        (a['errors'] and a['first_seen_ms'] <= ms)]
            row[f'within_{ms}ms'] = sum(bool(a['errors']) and a['first_seen_ms'] <= ms for a in eligible)
            row[f'eligible_{ms}ms'] = len(eligible)
        for tag, a in zip(ROUNDS, rows):
            row[tag+'_first_step'] = a['first_step']
            row[tag+'_first_seen_ms'] = a['first_seen_ms']
        table.append(row)
    total = sum(t['steps'] for t in table)
    errors = sum(t['errors'] for t in table)
    lines = ['# 实验十一 · 跨模型前向调度', '',
             f'设备 {env[0]}，{env[1] or "本机"}，PyTorch {env[4]["torch"]}。'
             f'两种子各正反序，完成 {len(table)*4} 组、{total:,} 步，异常 {errors:,} 步。'
             '同种子输入、权重、首层参考和第 64 层输出参考摘要正反序一致。', '',
             'A 每步同步，B 连续完整前向后统一校验，C 在窗口内按算子阶段执行。'
             '三者复用同一输入、权重与参考。D 使用共享权重，将归一化输出传入下一层，'
             '窗口开始时重置。MLA 额外使用转置权重回投。D 使用独立逐层参考。', '',
             'Dense 测 QKV、因果注意力和输出投影，Attention 单测 QK、Softmax、PV。'
             'MoE 用 4 专家选 2，FFN 使用 SwiGLU。MLA 保留 512+64 两个分支。'
             'stress 放大首个主投影权重，Attention 放大 V，MoE 放大专家首投影。', '']
    if env[0] == 'cpu':
        lines.extend(['本机使用 FP16 缩小图，8 个 token、隐藏维度 32。CPU 计时仅保留供排查，'
                      '不能据此推断 NPU 吞吐、故障率或检出排名。', ''])
    else:
        lines.extend(['NPU 上 MLA 沿用实验九尺寸与两套输入，其他图使用 512 个 token、隐藏维度 1024。'
                      '计时包含校验，首报时间为主机拿到整窗结果的时间。峰值含常驻 64 层参考。', ''])
    lines.extend(['|路径|输入|调度|长度|异常步|命中轮|ms/步|峰值 MiB|',
                  '|---|---|---|---:|---:|---:|---:|---:|'])
    for r in table:
        lines.append('|{model}|{profile}|{mode}|{width}|{errors}|{hit_rounds}|{ms_per_step}|{peak_mib}|'.format(**r))
    lines.extend(['', '[调度明细](summary.csv)'])
    export(root/'summary.csv', table)
    (root/'report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(total, errors)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    analyze(parser.parse_args().root)
