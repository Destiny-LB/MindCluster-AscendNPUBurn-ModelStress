"""Experiment 9. Synthetic checkpoint markers are confined to these tests."""
from contextlib import nullcontext
import json
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from sdc_lab import burst_analysis as analysis, mla_schedule as lab
from sdc_lab import schedule_analysis as sa


def markers():
    steps = (1, 4, 5, 8, 9, 16, 17, 32, 33, 64, 65, 80, 81, 128, 129, 160, 161, 256, 257, 320, 321)
    return {**{str(i): [lab.KEYS[j % 4]] for j, i in enumerate(steps)}, '337': list(lab.KEYS)}


def exercise(device, stream):
    import torch
    x = torch.ones((4, 16), device=device, dtype=torch.float16)
    w = torch.ones((16, 576), device=device, dtype=torch.float16)
    expected = markers()

    class Sample(lab.Forward):
        index = 0

        def finish(self, kv):
            self.index += 1
            result = super().finish(kv)
            for key in expected.get(str(self.index), []):
                value = result[key].clone()
                value[0, 0] += 1
                result[key] = value
            return result

    ref = lab.Forward(x, w, 'F').run()
    for group in lab.BURSTS:
        row = lab.measure(group, Sample(x, w, group), ref, 337, stream)
        yield group, row


class BurstTests(unittest.TestCase):
    def test_plan(self):
        jobs = lab.plan('burst', False)
        self.assertEqual(len(set(jobs)), 64)
        self.assertEqual(jobs[::-1], lab.plan('burst', True))
        self.assertEqual(lab.BURSTS[analysis.BASE], (16, 2, 0))
        for width, depth, ring in lab.BURSTS.values():
            if ring:
                self.assertGreaterEqual(ring, (depth + 1) * width)
                self.assertEqual(ring % width, 0)

    def check_samples(self, device, stream):
        for group, row in exercise(device, stream):
            with self.subTest(group=group):
                self.assertEqual(row['hits'], markers())
                self.assertEqual(row['errors'], len(markers()))
                if row['ring']:
                    self.assertEqual(row['slots'], 80)
                    self.assertEqual(row['reuse'], {'80': 257})

    def test_cpu_checkpoints(self):
        try:
            import torch
        except ImportError:
            self.skipTest('requires torch')

        def noop(*args):
            pass

        stream = SimpleNamespace(wait_event=noop, wait_stream=noop, synchronize=noop)
        cpu = SimpleNamespace(current_stream=lambda: stream, stream=lambda _: nullcontext(),
                              Event=lambda: SimpleNamespace(record=noop, synchronize=noop),
                              reset_peak_memory_stats=noop, max_memory_allocated=lambda: 1, synchronize=noop)
        # Only model the stream API here. Actual stream synchronization is tested on NPU.
        with patch.object(torch, 'npu', cpu, create=True):
            self.check_samples('cpu', stream)

    @unittest.skipUnless(os.getenv('BURST_TEST_DEVICE'), 'Set BURST_TEST_DEVICE for queue verification')
    def test_npu_checkpoints(self):
        import torch
        index = int(os.environ['BURST_TEST_DEVICE'])
        lab.bridge.FULL.setup(index)
        self.check_samples(f'npu:{index}', torch.npu.Stream(device=index))

    def test_positions_and_skips(self):
        rows = [dict(hits={'1': ['kv'], '2100': ['out']}, steps=2100), dict(hits={}, steps=0)]
        for width, _, _ in lab.BURSTS.values():
            positions = sa.batch_positions(rows, width)
            self.assertEqual(sum(x['steps'] for x in positions), 2100)
            self.assertEqual(sum(x['errors'] for x in positions), 2)
            self.assertGreater(positions[2099 % width]['errors'], 0)

    def test_report_and_pairing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for tag, (seed, reverse) in sa.ROUNDS.items():
                for side in ('ref', 'target'):
                    r = sample_report(side, seed, reverse)
                    if side == 'target':
                        case = {row['group']: row for row in r['rows'] if row['case'] == 'control'}
                        if tag == 'r1':
                            row = case['b64q4']
                            row.pop('reference')
                            row.update(pair=None, steps=0, events=[dict(kind='REFERENCE_ARBITRATION', pair=None)])
                            r['status'] = 'UNSTABLE_REFERENCE'
                        else:
                            row = case[analysis.BASE if tag == 'f1' else 'b64q4']
                            row.update(hits={'2100': ['kv', 'out']}, errors=1,
                                       keys={'kv': 1, 'out': 1}, first_step=2100)
                            r['status'] = 'MISMATCH'
                    folder = root / side / tag
                    folder.mkdir(parents=True)
                    (folder / lab.FILE).write_text(json.dumps(r), encoding='utf-8')
            result, text = analysis.analyze(root / 'target')
            self.assertIn('单卡', text)
            sample = next(s for s in result['summary'] if s['case'] == 'control' and s['group'] == 'b64q4')
            self.assertEqual((sample['gained'], sample['lost'], sample['paired']), (2, 1, 3))
            self.assertEqual(sample['budgets'], [0, 0, 2])
            self.assertEqual(sample['estimated_windows'][0], dict(ms=100, detected=0, measured=3))
            self.assertEqual(sample['estimated_windows'][1], dict(ms=500, detected=0, measured=3))
            self.assertEqual(sample['steps'], 6300)
            self.assertEqual(sample['positions'][51]['errors'], 2)
            _, text = analysis.analyze(root / 'target', root / 'ref')
            self.assertIn('INCONCLUSIVE', text)
            r['rows'][-1]['reuse'] = {'79': 2020}
            with self.assertRaises(ValueError):
                sa.validate(r)


def sample_report(label, seed, reverse):
    def tensor(h, w):
        return dict(shape=[h, w], stride=[w, 1], dtype='torch.float16', sha256='a' * 64)

    keys = {k: tensor(8192, {'kv_norm': 512, 'rope_input': 64}.get(k, 576)) for k in lab.KEYS}
    rows = []
    for c, g in lab.plan('burst', reverse):
        width, depth, ring = lab.BURSTS[g]
        slots = ring or 1
        rows.append(dict(case=c, group=g, width=width, depth=depth, ring=ring, pair='AB', reference=keys,
                         steps=2100, seconds=1., peak_bytes=1000, errors=0, hits={}, keys={}, events=[],
                         slots=slots, reuse={str(slots): 2100-slots}, first_step=None))
    cases = lab.BURST_CASES
    return dict(case='burst', label=label, seed=seed, reverse=reverse, device=0, status='PASS',
                configs={c: list(lab.mla_numeric.CASES[c]) for c in cases},
                inputs={c: [tensor(8192, 12288), tensor(12288, 576)] for c in cases},
                rows=rows, disagreements={c: {} for c in cases}, profile=False, models='m', code='test',
                env={k: k for k in sa.ENV}, steps=2100)
