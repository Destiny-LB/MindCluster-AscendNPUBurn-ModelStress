"""Independent checks of experiment 11 schedule semantics and evidence."""
import unittest

from sdc_lab import transfer_analysis as analysis

try:
    import torch
except ImportError:
    torch = None


class EvidenceTests(unittest.TestCase):
    def test_round_order(self):
        with self.assertRaisesRegex(ValueError, 'Case order'):
            analysis.validate(dict(seed=2123, reverse=False, cases=[]), 'f1')
        with self.assertRaisesRegex(ValueError, 'Wrong round'):
            analysis.validate(dict(seed=2123, reverse=True), 'f1')


@unittest.skipUnless(torch, 'Requires CPU PyTorch')
class TransferTests(unittest.TestCase):
    def test_schedule_order_and_checkpoints(self):
        from sdc_lab import transfer as t
        self.assertEqual(t.plan(False), analysis.JOBS)
        self.assertEqual(t.plan(True), analysis.JOBS[::-1])
        for model in t.MODELS:
            path = t.Pathway(model, 'model', 2123, 'cpu')
            history = []
            advance = path.advance

            def log(stage, x, row):
                history.append(stage)
                advance(stage, x, row)

            path.advance = log
            b = t.batch(path, 'B', 3)
            self.assertEqual(history, list(path.stages)*3)
            history.clear()
            c = t.batch(path, 'C', 3)
            self.assertEqual(history, [stage for stage in path.stages for _ in range(3)])
            self.assertFalse(any(any(row) for row in t.compare(b, c)))
            d = t.batch(path, 'D', 3)
            self.assertTrue(torch.equal(b[0]['out'], d[0]['out']))
            self.assertFalse(torch.equal(b[1]['out'], d[1]['out']))
            self.assertFalse(any(any(row) for row in t.compare(d, t.reference(path, 3))))

    def test_isolation_and_latency(self):
        from sdc_lab import transfer as t
        path = t.Pathway('FFN', 'stress', 2136, 'cpu')
        refs = t.reference(path, 3)
        refs[0]['out'] = refs[0]['out'] + 10
        r = t.measure(path, 'C', 3, 6, refs)
        self.assertEqual(r['hits'], {i: ['out'] for i in range(1, 7)})
        self.assertLessEqual(r['first_seen_ms'], r['seconds']*1000)
        with self.assertRaises(ValueError):
            t.measure(path, 'C', 3, 4, refs)
        with self.assertRaises(ValueError):
            t.batch(path, 'A', 3)

    def test_qk_prescale(self):
        from sdc_lab.transfer import Pathway
        path = Pathway('Dense', 'stress', 2136, 'cpu')
        row = {'qkv': torch.full((8, 96), 100., dtype=torch.float16)}
        path.advance('qk', path.data['x'], row)
        self.assertTrue(row['scores'].isfinite().all())
        self.assertAlmostEqual(float(row['scores'][0, 0, 0]), 80000 / 8**.5, delta=32.)
