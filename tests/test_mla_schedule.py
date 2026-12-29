"""Scheduling must preserve every logical output and all evidence per configuration."""
import json
from pathlib import Path
import tempfile
import unittest

from sdc_lab import mla_schedule as lab, schedule_analysis as analysis
from sdc_lab import mla_numeric as numeric


def digest(width, height=8192, value='0'):
    return dict(sha256=value * 64, dtype='torch.float16', shape=[height, width], stride=[width, 1])


def make_report(label='target', seed=2123, reverse=False):
    rows = []
    for c, g in lab.plan('control', reverse):
        keys = ['kv'] if g == 'A' else lab.KEYS
        ref = {k: digest({'kv_norm': 512, 'rope_input': 64}.get(k, 576)) for k in keys}
        rows.append(dict(case=c, group=g, pair='AB', reference=ref, steps=36, errors=0, hits={},
                         first_step=None, keys={}, events=[], seconds=1., slots=1, reuse={'1': 35}))
    return dict(case='control', label=label, seed=seed, reverse=reverse, status='PASS', device=0,
                configs={'control': list(lab.CASES['control'])}, models='m', code='test',
                env={k: k for k in analysis.ENV}, inputs={'control': [digest(12288), digest(576, 12288)]},
                rows=rows, steps=36, disagreements={'control': {}}, profile=False)


def numeric_report(label, seed=2123, reverse=False):
    r = make_report(label, seed, reverse)
    r.update(case='numeric', configs={}, inputs={}, disagreements={}, rows=[], stats={}, steps=2100)
    stats = dict(rms=1., peak=2., zeros=0.)
    for c, g in lab.plan('numeric', reverse):
        r['configs'][c] = list(numeric.CASES[c])
        dtype = 'torch.' + numeric.CASES[c][0]
        r['inputs'][c] = [dict(t, dtype=dtype) for t in [digest(12288), digest(576, 12288)]]
        r['stats'][c] = [stats.copy(), stats.copy()]
        r['disagreements'][c] = {}
        keys = ('kv',) if g == 'A' else lab.KEYS
        ref = {k: dict(digest({'kv_norm': 512, 'rope_input': 64}.get(k, 576)), dtype=dtype) for k in keys}
        r['rows'].append(dict(case=c, group=g, pair='AB', reference=ref, steps=2100, errors=0, hits={},
                              first_step=None, keys={}, events=[], seconds=1., slots=1, reuse={'1': 2099},
                              kv_stats=stats.copy()))
    return r


class NumericTests(unittest.TestCase):
    def test_matrix_separates_groups_and_partial_batch(self):
        forward = lab.plan('numeric', False)
        self.assertEqual(len(forward), 48)
        self.assertEqual(lab.plan('numeric', True), forward[::-1])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for tag, (seed, reverse) in analysis.ROUNDS.items():
                for side in ('ref', 'target'):
                    r = numeric_report(side, seed, reverse)
                    if side == 'target':
                        for row in r['rows']:
                            if (row['case'], row['group']) in [('control', 'A'), ('norm', 'F')]:
                                row.update(hits={'16': ['kv', 'out'], '2100': ['kv']} if row['group'] == 'F'
                                           else {'16': ['kv'], '2100': ['kv']},
                                           keys={'kv': 2, 'out': 1} if row['group'] == 'F' else {'kv': 2},
                                           first_step=16, errors=2)
                                r['status'] = 'MISMATCH'
                    d = root / side / tag
                    d.mkdir(parents=True)
                    (d/lab.FILE).write_text(json.dumps(r), encoding='utf-8')
            result, text = analysis.analyze(root/'ref', root/'target', True)
            self.assertIn('INCONCLUSIVE', text)
            self.assertIn('仅 F', text)
            a, f = result['summary'][2:4]
            self.assertEqual((a['lost'], a['gained'], f['lost'], f['gained']), (4, 0, 0, 4))
            self.assertEqual(f['positions'][3], dict(position=4, errors=4, steps=528))
            self.assertEqual(f['positions'][15], dict(position=16, errors=4, steps=524))
            self.assertEqual(sum(p['steps'] for p in f['positions']), 8400)
            self.assertEqual(sum(p['errors'] for p in f['positions']), 8)
            self.assertEqual(f['out_steps'], 4)
            self.assertIn('|norm|4/4|4/4|4/4|16/16/16/16|4|4|', text)

    def test_invalid_numeric_reports(self):
        for change in (lambda r: r.update(profile=True), lambda r: r['stats'].pop('control'),
                       lambda r: r['rows'][0]['kv_stats'].update(peak=float('inf')),
                       lambda r: r['inputs']['cast_fp32'][0].update(dtype='torch.float16'),
                       lambda r: r['rows'].pop()):
            r = numeric_report('target')
            change(r)
            with self.assertRaises(ValueError):
                analysis.validate(r)

    def test_transform_preserves_sign_matched_products(self):
        try:
            import torch
        except ImportError:
            self.skipTest('requires torch')
        x, w = torch.randn(3, 8), torch.randn(8, 5)
        a = numeric.transform(x, 'alternate', 1)
        b = numeric.transform(w, 'alternate', 0)
        self.assertTrue(torch.equal(a @ b, x.abs() @ w.abs()))
        self.assertTrue((a[:, 1::2] <= 0).all() and (b[::2] >= 0).all())
        for variant in ('uniform', 'sparse', 'tail', 'positive', 'alternate', 'gauss'):
            t = numeric.transform(x.half(), variant, 1)
            self.assertEqual(t.dtype, torch.float16)
            self.assertTrue(t.isfinite().all())


class ScheduleTests(unittest.TestCase):
    def test_schedule_order_and_views(self):
        class Instrument:
            def __init__(self):
                self.events = []

            def project(self):
                self.events.append('p')
                return len(self.events)

            def finish(self, kv):
                self.events.append('f')
                return kv

            def run(self):
                return self.finish(self.project())
        for g in 'DEF':
            model = Instrument()
            values = lab.forward_batch(model, g, 4)
            self.assertEqual(''.join(model.events), 'pfpfpfpf' if g == 'D' else 'ppppffff')
            self.assertEqual(values, [1, 3, 5, 7] if g == 'D' else [1, 2, 3, 4])

    def test_forward_and_all_checkpoint_flags(self):
        try:
            import torch
        except ImportError:
            self.skipTest('requires torch')
        for dtype in (torch.float16, torch.bfloat16):
            x = torch.randn(4, 9).to(dtype)
            w = torch.randn(9, 576).to(dtype)
            model = lab.Forward(x, w, 'B')
            ref = model.run()
            self.assertTrue(torch.equal(ref['kv'], x @ w))
            self.assertTrue(torch.equal(ref['out'], torch.cat((ref['kv_norm'], ref['rope_input']), 1)))
            for g in 'BCDEF':
                batch = lab.forward_batch(model, g, 4)
                self.assertFalse(lab.flags(batch, ref).any())
                for i, key in enumerate(lab.KEYS):
                    batch[i][key] = batch[i][key].clone()
                    batch[i][key][0, 0] += 1
                self.assertTrue(torch.equal(lab.flags(batch, ref), torch.eye(4, dtype=torch.bool)))

    def test_matrix_keeps_skips_and_measured_hits_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for tag, (seed, reverse) in analysis.ROUNDS.items():
                for side in ('ref', 'target'):
                    r = make_report(side, seed, reverse)
                    b = next(row for row in r['rows'] if row['group'] == 'B')
                    if tag == 'r1' and side == 'target':
                        b.pop('reference')
                        b.update(pair=None, steps=0, events=[dict(kind='REFERENCE_ARBITRATION',
                                                                pair=None, mismatches={'AB': ['kv']})])
                        r['status'] = 'UNSTABLE_REFERENCE'
                    if tag == 'f2' and side == 'target':
                        b.update(errors=1, keys={'kv': 1, 'out': 1}, hits={'36': ['kv', 'out']}, first_step=36)
                        r['status'] = 'MISMATCH'
                    d = root / side / tag
                    d.mkdir(parents=True)
                    (d/lab.FILE).write_text(json.dumps(r), encoding='utf-8')
            result, text = analysis.analyze(root/'ref', root/'target', True)
            b = result['summary'][1]
            self.assertEqual((b['errors'], b['steps'], b['detected'], b['ref_errors']), (1, 108, 1, 1))
            c = result['summary'][2]
            self.assertEqual((c['gained'], c['lost'], c['paired']), (0, 1, 3))
            self.assertIn('INCONCLUSIVE', text)
            self.assertIn('跳过', text)
            result['rounds']['r1']['target']['inputs']['control'][0]['sha256'] = 'e'*64
            with self.assertRaises(ValueError):
                analysis.aggregate(result['rounds'])

    def test_pair_rejects_invalid_evidence(self):
        a = make_report('ref')
        for mutate in (lambda r: r.update(code='other'), lambda r: r.update(seed=999),
                       lambda r: r['rows'].pop(), lambda r: r['rows'][2]['reference'].pop('out'),
                       lambda r: r['rows'][2].update(hits={'37': ['kv']}),
                       lambda r: r['rows'][2]['reference']['kv'].update(sha256='e'*64)):
            b = make_report()
            mutate(b)
            with self.assertRaises(ValueError):
                analysis.pair_reports(a, b)

    def test_cross_card_status(self):
        a, b = make_report('ref'), make_report()
        self.assertEqual(analysis.pair_reports(a, b)['comparison']['status'], 'PASS')
        for r in b['rows']:
            r['reference']['kv']['sha256'] = 'a'*64
        self.assertEqual(analysis.pair_reports(a, b)['comparison']['status'], 'MISMATCH')
        b['inputs']['control'][0]['sha256'] = 'b'*64
        self.assertEqual(analysis.pair_reports(a, b)['comparison']['status'], 'INPUT_MISMATCH')
