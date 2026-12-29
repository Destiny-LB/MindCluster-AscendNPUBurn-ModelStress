"""Checks for E12 workload accounting, timing, scheduling and E11 replay."""
import unittest
from unittest.mock import patch

from sdc_lab import scale_analysis as analysis
from sdc_lab.scale_plan import ANCHOR, SHAPES, cases, geometry, plan

try:
    import torch
except ImportError:
    torch = None


class DesignTests(unittest.TestCase):
    def test_matched_product(self):
        self.assertEqual(cases(True), cases(False)[::-1])
        self.assertEqual(len(set(cases(False))), 25)
        for m in ('MLA', 'Dense', 'FFN', 'MoE'):
            g = geometry(m, *SHAPES[m][0], False)
            self.assertEqual(g['flops'], 2*8192*12288*576)
            jobs = plan(g, [2, 100, 2], 10, 128, False)
            self.assertEqual(jobs, plan(g, [2, 100, 2], 10, 128, True)[::-1])
            self.assertIn(('work', 64, 128), jobs)
            self.assertIn(('time', 80, 160), jobs)

    def test_bounded_attention(self):
        g = geometry('Attention', 4096, 2048, False, 17*2**30)
        self.assertEqual(g['flops'], 2*4096**2*2048)
        self.assertEqual(g['cap'], 32)
        for name, w, n in plan(g, [1]*3, 9, 128, False):
            self.assertLessEqual(w, 32)
            self.assertEqual(n % w, 0)
            self.assertNotIn(name, ('gap16', 'sync16', 'C64'))
        with self.assertRaises(ValueError):
            geometry('Attention', 4096, 2048, False, 2**30)

    def test_distribution(self):
        row = dict(width=16, steps=48, hits={str(i): ['out'] for i in (14,15,16,17,18,22,26)})
        stats, pos = analysis.distribution(row)
        self.assertEqual([stats['q%d_hits'%i] for i in range(1,5)], [2, 1, 1, 3])
        self.assertEqual(stats['q4_rate'], .25)
        self.assertEqual((stats['first_position'], stats['longest'], stats['runs']), (14, 3, 4))
        self.assertEqual((stats['hit_windows'], stats['multi_hit_windows']), (2,2))
        self.assertEqual(pos[1], 1)
        self.assertEqual(analysis.distribution(dict(width=1, steps=4, hits={}))[0]['longest'], 0)
        for invalid in (0,49):
            with self.assertRaises(ValueError):
                analysis.distribution(dict(row, hits={invalid:['out']}))

    def test_eleven_first_positions(self):
        for w, hits, positions in [(16,[45,1408,750],[13,16,14]), (32,[93,123,118,95],[29,27,22,31]),
                                   (64,[107,42,44,55],[43,42,44,55])]:
            for i, p in zip(hits, positions):
                stats, _ = analysis.distribution(dict(width=w, steps=2112, hits={str(i): ['kv']}))
                self.assertEqual(stats['first_position'], p)

    def test_timing(self):
        for invalid in ([1,2], [1,2,0], [1,2,float('nan')]):
            with self.assertRaises(ValueError):
                analysis.timing(invalid)

    def test_duration_refinement(self):
        from sdc_lab.scale_match import tune
        w, log = tune(66, lambda n: [.66*n]*3, 64, 128)
        self.assertEqual(w, 100)
        self.assertEqual([a['width'] for a in log], [64, 100])
        w, log = tune(66, lambda n: [.1*n]*3, 32, 32)
        self.assertEqual((w, len(log)), (32, 1))

    def test_matched_pairs_use_actual_durations(self):
        base = dict(tag='f1', model='MLA', tokens=8192, hidden=12288, profile='stress',
                    mode='C64', width=64, steps=128, errors=2, work_ratio=1.,
                    product_ms=10., first_ms=38., ms_per_step=1.)
        other = dict(base, model='FFN', tokens=1536, hidden=3072, mode='time',
                     steps=144, errors=9, product_ms=12., time_ratio=1.)
        pair, = analysis.contrasts([base, other])
        self.assertFalse(pair['within_10pct'])
        self.assertEqual(pair['duration_ratio'], 1.2)
        self.assertAlmostEqual(pair['delta_per_1000'], 46.875)
        self.assertFalse(list(analysis.contrasts([base, dict(other, tag='r2')])))


@unittest.skipUnless(torch, 'Requires CPU PyTorch')
class PathTests(unittest.TestCase):
    def test_interruption_order(self):
        from sdc_lab import scale
        path = scale.build((*ANCHOR,'stress'), 2123, 'cpu', None)
        ref = scale.transfer.reference(path, 1)[0]
        events = []
        orig = path.advance
        def log(stage, x, r):
            events.append(stage)
            orig(stage, x, r)
        path.advance = log
        path.sync = lambda: events.append('sync')
        for name in ('B','C64','sync16','gap16'):
            events.clear()
            with patch.object(scale.time, 'sleep', side_effect=lambda _: events.append('pause')):
                flags = scale.window(path, name, 64, ref)
            self.assertFalse(any(map(any, flags)))
            segment = ['kv']*16
            gap = {'C64': [], 'sync16':['sync'], 'gap16':['sync','pause']}.get(name, [])
            expected = (segment+gap)*3 + segment + ['finish']*64
            self.assertEqual(events, ['kv','finish']*64 if name=='B' else expected)

    def test_all_paths_and_isolated_hit(self):
        from sdc_lab import scale
        for m, shapes in SHAPES.items():
            path = scale.build((m,*shapes[0],'stress'), 2136, 'cpu', None)
            ref = scale.transfer.reference(path, 1)[0]
            self.assertFalse(any(map(any, scale.window(path, 'B', 4, ref))))
            original = path.product
            calls = []
            def product(row):
                original(row)
                calls.append(1)
                if len(calls)==6:
                    row[{'MLA':'kv', 'Dense':'qkv', 'MoE':'gate_up', 'FFN':'gate_up',
                         'Attention':'scores'}[m]].fill_(0)
            path.product = product
            result = scale.measure(path, 'work', 4, 12, ref, [1]*3)
            self.assertEqual(list(result['hits']), [6])
            self.assertTrue(0 < result['first_seen_ms'] <= result['seconds']*1000)
            with self.assertRaisesRegex(ValueError, 'Incomplete'):
                scale.measure(path, 'time', 4, 5, ref, None)
