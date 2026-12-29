"""CPU-only checks for experiment six and its paired evidence."""
import json
from pathlib import Path
import tempfile
import unittest

import analyze
from sdc_lab import mla_continuity as lab


def measured(n):
    return dict(steps=n, seconds=.001*n, errors=0, keys={}, first_step=None, hit_steps=[])


def report(label):
    rows = []
    for g in lab.GROUPS:
        keys = lab.bridge.FWD if g in 'DE' else ['kv']
        t = dict(shape=[1], stride=[1], dtype='torch.float16', sha256='a'*64)
        row = dict(measured(36), group=g, left=t.copy(), right=t.copy(), events=[],
                   pair='native' if g == 'A' else 'AB', reference={k: t.copy() for k in keys},
                   slots=1, reuse={'1': 35})
        rows.append(row)
    return dict(status='PASS', rows=rows, label=label, seed=2123, steps=36,
                models='models', code='code', reverse=False, profile=False, case=lab.bridge.CASE,
                native=dict(direct=True, files={'matmul': 'digest'}),
                env=dict(device_name='npu', torch='t', torch_npu='n', driver='d', cann='c'),
                calibration=dict(samples=[measured(n) for n in (96, 96, 96, 128)]),
                kv_differences_vs_A=[])


class ContinuityTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.paths = [Path(tmp.name)/s for s in ('ref', 'target')]
        for path in self.paths:
            path.mkdir()
        self.ref, self.target = report('ref'), report('target')

    def analyze(self):
        for path, r in zip(self.paths, (self.ref, self.target)):
            (path/lab.FILE).write_text(json.dumps(r), encoding='utf-8')
        result, text = analyze.analyze_bridge(*self.paths, continuity=True)
        return result['comparison']['status'], text

    def test_pair(self):
        self.assertEqual(self.analyze()[0], 'PASS')
        self.target['rows'][4]['reference']['kv_norm']['sha256'] = 'b'*64
        self.assertEqual(self.analyze()[0], 'MISMATCH')
        for r in self.target['rows']:
            r['left']['sha256'] = 'c'*64
        self.assertEqual(self.analyze()[0], 'INPUT_MISMATCH')

    def test_mismatch_and_skip(self):
        self.target['rows'][2].update(errors=2, first_step=10, hit_steps=[10, 36], keys={'kv': 2})
        with self.assertRaises(ValueError):
            self.analyze()
        self.target['status'] = 'MISMATCH'
        status, text = self.analyze()
        self.assertEqual(status, 'INCONCLUSIVE')
        self.assertIn('2/36|10|kv × 2', text)
        d = self.target['rows'][3]
        d.pop('reference')
        d.update(steps=0, pair=None, events=[dict(kind='REFERENCE_ARBITRATION', pair=None,
                                                mismatches={'AB': ['kv']})])
        self.target['status'] = 'UNSTABLE_REFERENCE'
        self.assertIn('无法建立|跳过', self.analyze()[1])

    def test_reject_incomplete_or_incompatible(self):
        for key, value in [('seed', 2136), ('reverse', True), ('code', 'other'),
                           ('profile', True), ('steps', 37), ('rows', self.target['rows'][:-1])]:
            self.target = report('target')
            self.target[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.analyze()
        self.target = report('target')
        self.target['rows'][1]['left']['sha256'] = 'd'*64
        with self.assertRaises(ValueError):
            self.analyze()

    def test_pilot_and_reference_disagreement(self):
        self.target['calibration']['samples'][0].update(
            errors=1, keys={'kv': 1}, hit_steps=[8], first_step=8)
        self.target['status'] = 'MISMATCH'
        status, text = self.analyze()
        self.assertEqual(status, 'INCONCLUSIVE')
        self.assertIn('1/416', text)
        self.target['rows'][6]['reference']['kv']['sha256'] = 'c'*64
        with self.assertRaises(ValueError):
            self.analyze()
        self.target['kv_differences_vs_A'] = ['G']
        self.assertEqual(self.analyze()[0], 'INCONCLUSIVE')

    def test_timing_and_order(self):
        self.assertEqual(lab.order(True), 'AIHGFEDCB')
        self.assertEqual(lab.addresses([14, 21, 14, 21]), dict(slots=2, reuse={'2': 2}))
        data = [{'Type': 'MatMulV2', 'Start Time(us)': str(10*i), 'Duration(us)': '9.94'}
                for i in range(97)]
        rows = [dict(group='G', offset=1, steps=96)]
        self.assertEqual(lab.timing(rows, data, 97)['G']['boundary_us'], .06)
        with self.assertRaises(ValueError):
            lab.timing(rows, data, 98)

    def test_batch_tail(self):
        try:
            import torch
        except ImportError:
            self.skipTest('requires torch')
        for width in (4, 16):
            hits = [1, 8, 16, 17, 33, 34, 35, 36]
            iterator = iter({'kv': torch.tensor([int(i in hits)])} for i in range(1, 37))
            model = type('Probe', (), {'run': lambda self: next(iterator)})()
            self.assertEqual(lab.batched(model, torch.tensor([0]), 36, width), hits)
