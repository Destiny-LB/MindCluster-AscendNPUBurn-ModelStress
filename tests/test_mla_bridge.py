"""Offline tests for the paired A-F experiment, including failed references."""
import json
from pathlib import Path
import tempfile
import unittest

import analyze
from sdc_lab import mla_bridge as b


def report(label):
    rows = []
    for group in 'ABCDEF':
        keys = ['kv'] if group == 'A' else b.PARTIAL.get(group, b.FULL).KEYS
        row = dict(group=group, pair='native' if group == 'A' else 'AB',
                   errors=0, first_step=None, keys={}, steps=3,
                   left='a' if group in 'ABCD' else group, right='w' if group != 'F' else 'z',
                   reference={k: '0' for k in keys})
        if group != 'A':
            row['raw'] = 'a' if group != 'F' else 'x'
        if group in 'DEF':
            row['dy'] = 'y'
        rows.append(row)
    return dict(status='PASS', rows=rows, native={'version': '26.2.0'}, label=label,
                case=b.CASE, seed=2123, reverse=False, steps=3, models='models',
                env=dict(device_name='card', driver='d', torch='t', torch_npu='n', cann='c'),
                kv_differences_vs_A=[])


class TestBridge(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.paths = [Path(tmp.name)/s for s in ('ref', 'target')]
        for p in self.paths:
            p.mkdir()
        self.ref, self.test = report('ref'), report('target')

    def compare(self):
        for path, item in zip(self.paths, (self.ref, self.test)):
            (path/'bridge.json').write_text(json.dumps(item), encoding='utf-8')
        result, text = analyze.analyze_bridge(*self.paths)
        return result['comparison']['status'], text

    def test_guard_operands_and_plan(self):
        self.assertEqual(self.compare()[0], 'PASS')
        for index, key in [(1, 'left'), (2, 'right'), (3, 'dy'), (4, 'raw'), (5, 'right')]:
            self.test = report('target')
            self.test['rows'][index][key] = 'w' if index == 5 else 'invalid'
            with self.assertRaises(ValueError):
                self.compare()
        self.test = report('target')
        self.test['seed'] = 2
        with self.assertRaises(ValueError):
            self.compare()

    def test_cross_card(self):
        self.test['rows'][4]['reference']['dx'] = '1'
        self.assertEqual(self.compare()[0], 'MISMATCH')
        self.test['rows'][4]['left'] = 'other'
        self.assertEqual(self.compare()[0], 'INPUT_MISMATCH')

    def test_failures_are_retained(self):
        self.test['rows'][0].update(errors=2, first_step=1, keys={'kv': 2})
        self.test['status'] = 'MISMATCH'
        self.assertEqual(self.compare()[0], 'INCONCLUSIVE')
        self.test['rows'][1].update(pair=None, steps=0, events=[
            dict(kind='REFERENCE_ARBITRATION', mismatches={'AB': ['kv']})])
        self.test['status'] = 'UNSTABLE_REFERENCE'
        status, text = self.compare()
        self.assertEqual(status, 'INCONCLUSIVE')
        for part in ('跳过', '2/3', 'kv × 2'):
            self.assertIn(part, text)
        self.ref['status'] = 'MISMATCH'
        with self.assertRaises(ValueError):
            self.compare()

    def test_reference_disagreement(self):
        self.test['rows'][3]['reference']['kv'] = 'changed'
        with self.assertRaises(ValueError):
            self.compare()
        self.test.update(kv_differences_vs_A=['D'], status='MISMATCH')
        self.assertEqual(self.compare()[0], 'INCONCLUSIVE')
