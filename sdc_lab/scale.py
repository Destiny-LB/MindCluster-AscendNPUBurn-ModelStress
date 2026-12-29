"""Experiment 12. Change projection geometry, burst duration and interruptions."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import time

import torch

from . import digests, mla_bridge, transfer
from .scale_plan import ANCHOR, STAGE, cases, geometry, plan


class Pathway(transfer.Pathway):
    """Keep raw projection checkpoints. Bound FP16 products downstream of large projections."""
    def advance(self, stage, x, r):
        if stage == 'act' and self.stress:
            gate, up = (r['gate_up'] * .5).chunk(2, -1)
            r['swiglu'] = torch.nn.functional.silu(gate) * up
        elif stage == 'qk' and self.stress and self.model == 'Dense':
            q, k, _ = r['qkv'].chunk(3, -1)
            r['scores'] = self.heads(q / (2*self.d**.5)) @ self.heads(k * .5).transpose(-1, -2)
        elif stage == 'gmm' and self.tn is not None:
            r['gate_up'] = self.grouped(r['permuted'], self.data['w'], r['groups'])
        else:
            super().advance(stage, x, r)
            if stage == 'route' and self.tn is not None:
                r['permuted'], r['order'] = self.tn.npu_moe_token_permute(x, r['ids'])
                ordered = r['ids'].long().flatten().sort().values.int()
                r['groups'] = self.tn.npu_moe_compute_expert_tokens(ordered, 4).long()

    def sync(self):
        if self.tn is not None:
            torch.npu.synchronize()

    def prepare(self):
        row = {}
        for stage in self.stages:
            if stage == STAGE[self.model]:
                return row
            self.advance(stage, self.data['x'], row)
        raise ValueError('Missing product')

    def product(self, row):
        self.advance(STAGE[self.model], self.data['x'], row)

    def finish(self, row):
        for stage in self.stages[self.stages.index(STAGE[self.model])+1:]:
            self.advance(stage, self.data['x'], row)


def calibrate(path, width):
    """Time only the product burst, with identical allocations and no per-step fence."""
    samples = []
    for _ in range(4):
        rows = [path.prepare() for _ in range(width)]
        path.sync()
        start = time.perf_counter()
        for row in rows:
            path.product(row)
        path.sync()
        samples.append((time.perf_counter()-start)*1000)
        del row, rows
    return samples[1:]


def window(path, name, width, ref):
    # Only the chosen stage is batched across steps. Release large downstream
    # scores after enqueueing their comparisons, with one host read per window.
    flags = []
    rows = []
    if name not in ('A', 'B'):
        rows = [path.prepare() for _ in range(width)]
        for i, row in enumerate(rows):
            if name in ('sync16', 'gap16') and i and i % 16 == 0:
                path.sync()
                if name == 'gap16':
                    time.sleep(.001)
            path.product(row)
    for i in range(width):
        if rows:
            row = rows[i]
            rows[i] = None
        else:
            row = path.prepare()
            path.product(row)
        path.finish(row)
        if row.keys() != ref.keys():
            raise ValueError('Different checkpoints')
        for key, v in row.items():
            if v.shape != ref[key].shape or v.dtype != ref[key].dtype:
                raise ValueError('Different tensor layout')
            flags.append((v != ref[key]).any())
        del v, row
    return torch.stack(flags).reshape(width, -1).cpu().tolist()


def measure(path, name, width, steps, ref, timing):
    if steps <= 0 or steps % width:
        raise ValueError('Incomplete windows')
    path.sync()
    if path.tn is not None:
        torch.npu.reset_peak_memory_stats()
    hits, first = {}, None
    start = time.perf_counter()
    for base in range(0, steps, width):
        flags = window(path, name, width, ref)
        for i, changes in enumerate(flags):
            if any(changes):
                if first is None:
                    first = (time.perf_counter()-start)*1000
                hits[base+i+1] = [k for k, changed in zip(ref, changes) if changed]
    seconds = time.perf_counter()-start
    peak = torch.npu.max_memory_allocated()/2**20 if path.tn is not None else None
    return dict(mode=name, width=width, steps=steps, seconds=seconds, peak_mib=peak,
                errors=len(hits), hits=hits, first_step=next(iter(hits), None),
                first_seen_ms=first, product_ms=timing, checkpoints=list(ref))


def build(spec, seed, device, tn):
    m, t, h, p = spec
    g = geometry(m, t, h, tn is None)
    return Pathway(m, p, seed, device, tn, shape=(g['t'], g['h'], g['head']))


def signature(tensors):
    return {k: digests.fingerprint(v) for k, v in tensors.items()}


def save(dest, data):
    tmp = dest / 'scale.tmp'
    tmp.write_text(json.dumps(data, indent=2), encoding='utf-8')
    tmp.replace(dest / 'scale.json')


def run(args):
    torch.set_num_threads(1 if args.device is None else 2)
    torch.use_deterministic_algorithms(True)
    tn, device, env = None, 'cpu', dict(torch=str(torch.__version__))
    if args.device is not None:
        import torch_npu as tn
        env.update(mla_bridge.FULL.setup(args.device), **digests.runtime_versions())
        device = 'npu:%d' % args.device
    args.output.mkdir(parents=True)
    sources = ['scale', 'scale_plan', 'transfer', 'mla_bridge', 'digests']
    code = {s: sha256(Path(__file__).with_name(s+'.py').read_text(encoding='utf-8').encode()).hexdigest()
            for s in sources}
    data = dict(status='RUNNING', seed=args.seed, reverse=args.reverse, device=device,
                label=args.label, env=env, steps=args.steps, code=code, models=digests.model_signature(), cases=[])
    save(args.output, data)
    try:
        anchor = build((*ANCHOR, 'stress'), args.seed, device, tn)
        data['anchor_ms'] = calibrate(anchor, 64)
        target = median(data['anchor_ms'])
        print('MLA64 product target ms', target)
        del anchor
        bad = False
        for spec in cases(args.reverse):
            m, t, h, p = spec
            if tn is not None:
                torch.npu.empty_cache()
                torch.npu.reset_peak_memory_stats()
                free = torch.npu.mem_get_info()[0]
            path = build(spec, args.seed, device, tn)
            ref = transfer.reference(path, 1)[0]
            budget = None
            if tn is not None:
                budget = free - torch.npu.max_memory_allocated()
            g = geometry(m, t, h, tn is None, budget)
            c = dict(model=m, tokens=t, hidden=h, profile=p, geometry=g, budget=budget,
                     data=signature(path.data), reference=signature(ref), rows=[])
            data['cases'].append(c)
            samples = c['calibration_ms'] = calibrate(path, min(g['cap'], 16))
            timings = {min(g['cap'], 16): samples}
            for name, width, steps in plan(g, samples, target, args.steps, args.reverse):
                if name.startswith('C') or name in ('time', 'work'):
                    if width not in timings:
                        timings[width] = calibrate(path, width)
                    timing = timings[width]
                else:
                    timing = None
                row = measure(path, name, width, steps, ref, timing)
                c['rows'].append(row)
                print(*spec, name, width, steps, row['errors'], round(row['seconds'], 4), flush=True)
                bad |= bool(row['errors'])
                if bad and not args.continue_on_mismatch:
                    data['status'] = 'MISMATCH'
                    save(args.output, data)
                    return 2
            save(args.output, data)
            del path, ref
        data['status'] = 'MISMATCH' if bad else 'PASS'
        save(args.output, data)
        return 2 if bad else 0
    except Exception as exc:
        data.update(status='ERROR', reason=str(exc))
        save(args.output, data)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', type=int)
    parser.add_argument('--label')
    parser.add_argument('--steps', type=int, default=512)
    parser.add_argument('--seed', type=int, default=2123)
    parser.add_argument('--reverse', action='store_true')
    parser.add_argument('--continue-on-mismatch', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.device is not None and (args.device < 0 or not args.label):
        parser.error('NPU needs a nonnegative logical index and a physical label')
    if args.steps < 64 or args.steps % 64:
        parser.error('Use a positive multiple of 64 steps')
    with torch.no_grad():
        return run(args)


if __name__ == '__main__':
    raise SystemExit(main())
