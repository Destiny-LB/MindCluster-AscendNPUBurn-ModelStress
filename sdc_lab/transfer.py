"""Experiment 11. Synchronous, equal-work scheduling controls for five forward paths."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import torch

from . import digests, mla_bridge, mla_numeric
from .models._common import rms_norm

MODELS = ('MLA', 'Dense', 'FFN', 'Attention', 'MoE')
PROFILES = ('model', 'stress')
WIDTHS = (1, 16, 32, 64)


class Pathway:
    """An independent step exposes the same stages and checkpoints in A/B/C."""
    def __init__(self, model, profile, seed, device, tn=None, *, full_cpu=False, shape=None):
        self.model = model
        self.device = device
        self.tn = tn
        self.stress = profile == 'stress'
        small = device == 'cpu' and not full_cpu
        t, h, d = (8, 32, 8) if small else (512, 1024, 128)
        if model == 'MLA' and not small:
            t, h = mla_bridge.T, mla_bridge.H
        if shape is not None:
            t, h, d = shape
        self.h, self.d = h, d
        self.dtype = torch.float16
        self.data = {}
        rng = torch.Generator().manual_seed(seed)

        def draw(name, *shape, scale=1.):
            a = torch.randn(shape, generator=rng) * scale
            self.data[name] = a.to(device=device, dtype=self.dtype)

        first = 1. if self.stress else h**-.5
        if model == 'MLA' and device != 'cpu':
            # Identical inputs to experiment 9, including the model weight rescaling.
            if shape is None:
                x, w = mla_numeric.operands('model_unit_w' if self.stress else 'model', seed, device)
            else:
                params = dict(hidden=h, width=576, precision='fp16', profile='normal')
                block = mla_bridge.FULL.Model(t, seed, **params)
                x, w = self.norm(block.x.detach()), block.weights[0].detach()
                if self.stress:
                    w = (w.float() * h**.5).to(self.dtype)
            self.data.update(x=x, w=w)
        else:
            draw('x', t, h)
            self.data['x'] = self.norm(self.data['x'])
            if model == 'MLA':
                draw('w', h, 576, scale=first)
            elif model == 'Dense':
                draw('w', h, 3*h, scale=first)
                draw('o', h, h, scale=h**-.5)
            elif model == 'Attention':
                draw('k', t, h)
                draw('v', t, h, scale=h**.5 if self.stress else 1.)
            elif model == 'FFN':
                draw('w', h, 4*h, scale=first)
                draw('down', 2*h, h, scale=(2*h)**-.5)
            elif model == 'MoE':
                draw('router', h, 4, scale=h**-.5)
                draw('w', 4, h, 2*h, scale=first)
                draw('down', 4, h, h, scale=h**-.5)
            else:
                raise ValueError(model)
        if model in ('Dense', 'Attention'):
            self.data['mask'] = torch.ones(t, t, dtype=torch.bool).triu(1).to(device)
        self.stages = {
            'MLA': ('kv', 'finish'), 'Dense': ('qkv', 'qk', 'p', 'pv', 'project'),
            'Attention': ('qk', 'p', 'pv'), 'FFN': ('gate_up', 'act', 'down'),
            'MoE': ('router', 'route', 'gmm', 'act', 'expert', 'combine'),
        }[model]

    def norm(self, x):
        return rms_norm(x, self.dtype)

    def heads(self, x):
        return x.reshape(len(x), -1, self.d).transpose(0, 1)

    def advance(self, stage, x, r):
        w, tn = self.data, self.tn
        if stage == 'kv':
            r['kv'] = x @ w['w']
        elif stage == 'finish':
            latent, rope = r['kv'].split((512, 64), -1)
            r['kv_norm'], r['rope_input'] = self.norm(latent), rope
            r['out'] = torch.cat((r['kv_norm'], rope), -1)
        elif stage == 'qkv':
            r['qkv'] = x @ w['w']
        elif stage == 'qk':
            q, k = r['qkv'].chunk(3, -1)[:2] if 'qkv' in r else (x, w['k'])
            # Apply the usual attention scale before FP16 score materialization.
            # Dense stress QK can exceed 65504 if the cast precedes scaling.
            if self.model == 'Dense':
                q = q / self.d**.5
            r['scores'] = self.heads(q) @ self.heads(k).transpose(-1, -2)
        elif stage == 'p':
            logits = r['scores'].float()
            if self.model == 'Attention':
                logits = logits / self.d**.5
            logits = logits.masked_fill(w['mask'], -torch.inf)
            r['prob'] = logits.softmax(-1).to(self.dtype)
        elif stage == 'pv':
            v = r['qkv'].chunk(3, -1)[2] if 'qkv' in r else w['v']
            z = (r['prob'] @ self.heads(v)).transpose(0, 1).reshape_as(x)
            r['context' if 'qkv' in r else 'out'] = z
        elif stage == 'project':
            r['out'] = x + r['context'] @ w['o']
        elif stage == 'gate_up':
            r['gate_up'] = x @ w['w']
        elif stage == 'act':
            gate, up = r['gate_up'].chunk(2, -1)
            r['swiglu'] = torch.nn.functional.silu(gate) * up
        elif stage == 'down':
            r['out'] = x + r['swiglu'] @ w['down']
        elif stage == 'router':
            r['router'] = x @ w['router']
        elif stage == 'route':
            prob, ids = r['router'].float().softmax(-1).topk(2)
            r['ids'] = ids.int()
            r['prob'] = (prob / prob.sum(-1, keepdim=True)).to(self.dtype)
        elif stage == 'gmm':
            if tn is None:
                r['gate_up'] = (x[:, None, None, :] @ w['w'][r['ids'].long()]).squeeze(-2)
            else:
                z, r['order'] = tn.npu_moe_token_permute(x, r['ids'])
                ordered = r['ids'].long().flatten().sort().values.int()
                r['groups'] = tn.npu_moe_compute_expert_tokens(ordered, 4).long()
                r['gate_up'] = self.grouped(z, w['w'], r['groups'])
        elif stage == 'expert':
            if tn is None:
                r['expert'] = (r['swiglu'].unsqueeze(-2) @ w['down'][r['ids'].long()]).squeeze(-2)
            else:
                r['expert'] = self.grouped(r['swiglu'], w['down'], r['groups'])
        elif stage == 'combine':
            if tn is None:
                y = (r['expert'] * r['prob'].unsqueeze(-1)).sum(1)
            else:
                y = tn.npu_moe_token_unpermute(r['expert'], r['order'], probs=r['prob'])
            r['out'] = x + y
        else:
            raise ValueError(stage)

    def grouped(self, x, weight, groups):
        return self.tn.npu_grouped_matmul([x], [weight], group_list=groups, split_item=3,
                                          group_type=0, group_list_type=0)[0]

    def feedback(self, out):
        if self.model == 'MLA':
            # Adapt 576 back to H with the tied transpose. Bound the input to this extra projection.
            out = self.norm(out) @ self.data['w'].T
        return self.norm(out)


def batch(path, mode, length):
    """D is a tied stack. In A the caller synchronizes after every single step."""
    if mode not in ('A', 'B', 'C', 'D') or (mode == 'A' and length != 1):
        raise ValueError('Invalid mode or width')
    x = path.data['x']
    rows = [{} for _ in range(length)]

    def run(i, stage):
        path.advance(stage, x, rows[i])

    if mode == 'C':
        for stage in path.stages:
            for i in range(length):
                run(i, stage)
    else:
        for i in range(length):
            if i and mode == 'D':
                x = path.feedback(rows[i-1]['out'])
            for stage in path.stages:
                run(i, stage)
    return rows


def compare(rows, refs):
    flags = []
    for i, row in enumerate(rows):
        ref = refs[i] if len(refs) > 1 else refs[0]
        if row.keys() != ref.keys():
            raise ValueError('Checkpoint set changed')
        for k, v in row.items():
            if v.shape != ref[k].shape or v.dtype != ref[k].dtype:
                raise ValueError('Checkpoint shape or dtype changed')
            flags.append((v != ref[k]).any())
    return torch.stack(flags).reshape(len(rows), -1).cpu().tolist()


def reference(path, width):
    # Build the depth-specific reference one layer at a time, independently of batch scheduling.
    refs = []
    x = path.data['x']
    for i in range(width):
        if i:
            x = path.feedback(refs[-1]['out'])
        row = {}
        for stage in path.stages:
            path.advance(stage, x, row)
        refs.append(row)
    if not torch.stack([v.isfinite().all() for row in refs for v in row.values()
                        if v.is_floating_point()]).all().item():
        raise RuntimeError('Nonfinite reference')
    repeat = batch(path, 'D', width)
    if any(any(row) for row in compare(repeat, refs)):
        raise RuntimeError('Unstable reference')
    return refs


def measure(path, mode, width, steps, refs):
    if steps < 1 or steps % width:
        raise ValueError('Use whole windows')
    expected = refs[:width] if mode == 'D' else refs[:1]
    keys = list(refs[0])
    if path.tn is not None:
        torch.npu.synchronize()
        torch.npu.reset_peak_memory_stats()
    start = time.perf_counter()
    hits = {}
    first_ms = None
    for j in range(0, steps, width):
        rows = batch(path, mode, width)
        flags = compare(rows, expected)
        if any(any(f) for f in flags):
            if first_ms is None:
                first_ms = (time.perf_counter() - start)*1000
            for i, f in enumerate(flags):
                if any(f):
                    hits[j+i+1] = [k for k, changed in zip(keys, f) if changed]
        del rows
    seconds = time.perf_counter() - start
    peak = torch.npu.max_memory_allocated() / 2**20 if path.tn is not None else None
    return dict(mode=mode, width=width, steps=steps, seconds=seconds, peak_mib=peak,
                errors=len(hits), first_step=next(iter(hits), None), first_seen_ms=first_ms,
                hits=hits, checkpoints=keys)


def plan(reverse):
    jobs = [('A', 1)] + [(m, w) for w in WIDTHS for m in 'BCD']
    return jobs[::-1] if reverse else jobs


def save(output, report):
    temp = output / 'transfer.tmp'
    temp.write_text(json.dumps(report, indent=2), encoding='utf-8')
    temp.replace(output / 'transfer.json')


def run(args):
    torch.set_num_threads(1 if args.device is None else 2)
    torch.use_deterministic_algorithms(True)
    tn = None
    device = 'cpu'
    env = dict(torch=str(torch.__version__))
    if args.device is not None:
        import torch_npu as tn
        env.update(mla_bridge.FULL.setup(args.device), **digests.runtime_versions())
        device = 'npu:%d' % args.device
    args.output.mkdir(parents=True)
    report = dict(device=device, label=args.label, env=env, seed=args.seed, reverse=args.reverse,
                  code=sha256(Path(__file__).read_text(encoding='utf-8').encode()).hexdigest(),
                  models=digests.model_signature(), steps=args.steps, cases=[], status='RUNNING')
    save(args.output, report)
    order = [(m, p) for m in MODELS for p in PROFILES]
    for model, profile in (order[::-1] if args.reverse else order):
        path = Pathway(model, profile, args.seed, device, tn)
        case = dict(model=model, profile=profile, data={k: digests.fingerprint(v) for k, v in path.data.items()},
                    rows=[])
        report['cases'].append(case)
        try:
            refs = reference(path, max(WIDTHS))
        except RuntimeError as e:
            report.update(status='REFERENCE_ERROR', reason=str(e))
            save(args.output, report)
            raise
        case['reference'] = {k: digests.fingerprint(v) for k, v in refs[0].items()}
        case['last_reference'] = digests.fingerprint(refs[-1]['out'])
        if tn is not None:
            case['resident_mib'] = torch.npu.memory_allocated() / 2**20
        for mode, width in plan(args.reverse):
            row = measure(path, mode, width, args.steps, refs)
            case['rows'].append(row)
            print(model, profile, mode, width, row['errors'], round(row['seconds'], 4), flush=True)
            if row['errors'] and not args.continue_on_mismatch:
                report.update(status='MISMATCH')
                save(args.output, report)
                return 2
        save(args.output, report)
        del refs, path
    bad = any(r['errors'] for c in report['cases'] for r in c['rows'])
    report['status'] = 'MISMATCH' if bad else 'PASS'
    save(args.output, report)
    return 2 if bad else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', type=int, help='Logical NPU index. Omit for CPU.')
    parser.add_argument('--label')
    parser.add_argument('--steps', type=int, default=128)
    parser.add_argument('--seed', type=int, default=2123)
    parser.add_argument('--reverse', action='store_true')
    parser.add_argument('--continue-on-mismatch', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.device is not None and (args.device < 0 or not args.label):
        parser.error('NPU needs a nonnegative index and physical label')
    if args.steps < 64 or args.steps % 64:
        parser.error('Use a positive multiple of 64 steps')
    with torch.no_grad():
        return run(args)


if __name__ == '__main__':
    raise SystemExit(main())
