"""E12 supplemental experiment. Recalibrate equal-time windows at two durations."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from .scale_plan import ANCHOR, SHAPES, nearest
from .transfer_analysis import export, require


def targets(model):
    # The long target exceeds the space for Attention scores on the control card.
    return (16,) if model == 'Attention' else (16, 64)


def tune(target, measure, start, cap):
    trials = []
    width = start
    for _ in range(3):
        samples = measure(width)
        trials.append(dict(width=width, samples=samples))
        revised = nearest(target*width/median(samples), cap)
        if revised in [t['width'] for t in trials]:
            break
        width = revised
    best = min(trials, key=lambda t: abs(median(t['samples'])/target-1))
    return best['width'], trials


def validated_rows(root):
    from .scale_analysis import collect, distribution, timing
    # Validate all four main rounds before pairing any supplementary data.
    list(collect(root))
    table = []
    version = None
    for tag in ('f1','r2','r1','f2'):
        data = json.loads((root/tag/'scale.json').read_text(encoding='utf-8'))
        extra = json.loads((root/'match'/tag/'scale.json').read_text(encoding='utf-8'))
        require(version is None or version == extra['match_code'], 'Mixed supplement code')
        version = extra['match_code']
        require(all(data[k]==extra[k] for k in ('env','device','label','seed','reverse','steps','code','models')),
                'Supplement environment differs')
        require(extra['status'] in ('PASS','MISMATCH'), 'Incomplete supplement')
        direction = -1 if data['reverse'] else 1
        require([c['model'] for c in extra['cases']]==list(SHAPES)[::direction], 'Case order')
        bad = False
        for c in extra['cases']:
            m = c['model']
            original = next(x for x in data['cases'] if x['model']==m and x['profile']=='stress'
                            and (x['tokens'],x['hidden'])==SHAPES[m][0])
            require(c['cap'] in (8, 16, 32, 64, 128), 'Invalid capacity')
            require(all(c[k]==original[k] for k in ('data','reference')), 'Seed input or reference changed')
            require([a['target'] for a in c['rows']]==list(targets(m))[::direction], 'Incomplete targets')
            for a in c['rows']:
                w, n, length = a['width'], a['steps'], a['target']
                target = timing(extra['anchors'][str(length)])
                if m == 'MLA':
                    require(w == length and not a['trials'], 'Unexpected anchor width')
                else:
                    trials = iter(a['trials'])
                    def replay(width):
                        trial = next(trials)
                        require(trial['width']==width, 'Bad calibration width')
                        timing(trial['samples'])
                        return trial['samples']
                    chosen, log = tune(target, replay, min(64,c['cap']), c['cap'])
                    require(chosen == w and log == a['trials'], 'Unexpected width')
                hits = a['hits']
                require(0 < w <= c['cap'] and a['mode'] == 'time' and a['checkpoints'] == list(c['reference'])
                        and n==max(1,round(data['steps']/w))*w and a['seconds']>0 and a['errors']==len(hits)
                        and a['first_step']==min(map(int,hits),default=None)
                        and (0<a['first_seen_ms']<=a['seconds']*1000 if hits else a['first_seen_ms'] is None)
                        and all(keys and set(keys)<=set(c['reference']) for keys in hits.values()), 'Invalid hits')
                bad |= bool(hits)
                stats, _ = distribution(a)
                ms = timing(a['product_ms'])
                table.append((a, dict(tag=tag, model=m, target=length, target_ms=target, width=w,
                                  product_ms=ms, ratio=ms/target, within_10pct=.9<=ms/target<=1.1,
                                  steps=n, errors=len(hits), first_ms=a['first_seen_ms'], **stats)))
        require(extra['status']==('MISMATCH' if bad else 'PASS'), 'Status mismatch')
    return table


def report(root):
    table = [stats for _, stats in validated_rows(root)]
    export(root/'match'/'summary.csv', table)
    print(len(table), sum(x['steps'] for x in table), sum(x['errors'] for x in table))


def run(args):
    import torch
    from . import scale as s
    from .scale_plan import geometry

    data = json.loads((args.root/args.tag/'scale.json').read_text(encoding='utf-8'))
    for k, digest in data['code'].items():
        require(sha256(Path(s.__file__).with_name(k+'.py').read_text(encoding='utf-8').encode()).hexdigest()
                ==digest, 'Changed measurement code')
    device, tn = data['device'], None
    require(device==('cpu' if args.device is None else 'npu:%d'%args.device)
            and data['label']==args.label, 'Explicit device must match main run')
    torch.set_num_threads(1 if device=='cpu' else 2)
    torch.use_deterministic_algorithms(True)
    env = dict(torch=str(torch.__version__))
    if device!='cpu':
        import torch_npu as tn
        env.update(s.mla_bridge.FULL.setup(args.device), **s.digests.runtime_versions())
    require(data['env']==env and data['status'] in ('PASS','MISMATCH'), 'Check main run')
    dest = args.root/'match'/args.tag
    dest.mkdir(parents=True)
    extra = {k:data[k] for k in ('env','device','label','seed','reverse','steps','code','models')}
    extra.update(status='RUNNING', cases=[],
                 match_code=sha256(Path(__file__).read_text(encoding='utf-8').encode()).hexdigest())
    s.save(dest, extra)
    seed = data['seed']
    direction = -1 if data['reverse'] else 1
    with torch.no_grad():
        anchor = s.build((*ANCHOR,'stress'), seed, device, tn)
        anchors = extra['anchors'] = {w:s.calibrate(anchor,w) for w in (16,64)}
        del anchor
        bad = False
        for model in list(SHAPES)[::direction]:
            t,h = SHAPES[model][0]
            if tn is not None:
                torch.npu.empty_cache()
                torch.npu.reset_peak_memory_stats()
                free = torch.npu.mem_get_info()[0]
            path = s.build((model,t,h,'stress'),seed,device,tn)
            ref = s.transfer.reference(path,1)[0]
            budget = None if tn is None else free-torch.npu.max_memory_allocated()
            cap = geometry(model,t,h,tn is None,budget)['cap']
            c = dict(model=model, data=s.signature(path.data), reference=s.signature(ref), cap=cap, rows=[])
            original = next(x for x in data['cases'] if x['model']==model and x['profile']=='stress'
                            and (x['tokens'],x['hidden'])==(t,h))
            require(all(c[k]==original[k] for k in ('data','reference')), 'Seed input or reference changed')
            extra['cases'].append(c)
            for length in list(targets(model))[::direction]:
                target = median(anchors[length])
                w, log = length, []
                if model!='MLA':
                    w, log = tune(target, lambda n: s.calibrate(path,n),min(64,cap),cap)
                require(w<=cap,'Cannot fit anchor')
                steps = max(1,round(data['steps']/w))*w
                # A fresh sample scores the selected width. No use of mismatches for tuning.
                ms = s.calibrate(path,w)
                row = s.measure(path,'time',w,steps,ref,ms)
                row.update(target=length,trials=log)
                c['rows'].append(row)
                print(model,length,w,steps,median(ms)/target,row['errors'],flush=True)
                bad |= bool(row['errors'])
                if bad and not args.continue_on_mismatch:
                    extra['status']='MISMATCH'
                    s.save(dest,extra)
                    return 2
            s.save(dest,extra)
            del path,ref
        extra['status']='MISMATCH' if bad else 'PASS'
        s.save(dest,extra)
        return 2 if bad else 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--tag',choices=('f1','r2','r1','f2'))
    parser.add_argument('--device',type=int)
    parser.add_argument('--label')
    parser.add_argument('--continue-on-mismatch',action='store_true')
    args = parser.parse_args()
    if args.tag:
        raise SystemExit(run(args))
    report(args.root)
