"""CPU-only checks for the HTML exposed to the operator."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest

from sdc_lab import photo_report as report
from sdc_lab.transfer_analysis import JOBS, MODELS, ROUNDS


class PhotoReportTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def write(self, filename, value):
        path = self.root / filename
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(value), encoding='utf-8')

    def test_main_signatures_arbitration_and_truncation(self):
        args = dict(label='physical-5', duration=None, smoke=True, suite='baseline')
        jobs = [dict(model='simplified_dense', slot=i, tokens=128, seed=2123) for i in (1, 2)]
        s = dict(steps=3, errors=2, measured_s=1, skipped_cases=1, reference_errors=2,
                 total_errors=4, cases=1, planned_cases=2, args=args, status='UNSTABLE_REFERENCE', env={})
        self.write('summary.json', s)
        self.write('plan.json', jobs)
        a, b = [dict(job, case=i) for i, job in enumerate(jobs, 1)]
        events = [dict(a, kind='REFERENCE_ARBITRATION', pair='BC'),
                  dict(a, kind='MISMATCH', case_step=1),
                  dict(a, kind='CASE_DONE', case_steps=3, case_errors=2,
                       error_signatures=[dict(keys=['x', 'y'], count=2)]),
                  dict(b, kind='REFERENCE_ARBITRATION', pair=None),
                  dict(b, kind='CASE_SKIPPED'), dict(kind='END', status=s['status'])]
        path = self.root / 'events.jsonl'
        path.write_text('\n'.join(map(json.dumps, events)), encoding='utf-8')
        data = report.load(self.root)
        self.assertEqual(report.totals(data.rows), (3, 2, 2, 1))
        page = report.render(data, '<script>bad()</script>', '冒烟', 'target')
        self.assertIn('x + y', page)
        self.assertIn('&lt;script&gt;', page)
        self.assertNotIn('<script>bad()', page)
        self.assertNotIn(str(self.root), page)
        self.write('summary.json', dict(s, errors=4))
        with self.assertRaises(ValueError):
            report.load(self.root)
        self.write('summary.json', s)
        path.write_text('\n'.join(map(json.dumps, events[:-1])), encoding='utf-8')
        with self.assertRaises(ValueError):
            report.load(self.root)

    def test_paired_analysis_never_pools_cards(self):
        row = dict(group='M01', profile='normal', steps=5, errors=0, keys=[], first_step=None, pair='AB')
        ref = dict(label='ref-card', suite='mla_coverage', status='PASS', rows=[row], env={})
        test = dict(ref, label='test-card', status='MISMATCH',
                    rows=[dict(row, errors=1, keys=['kv', 'out'], first_step=2)])
        self.write('analysis.json', dict(reference=ref, target=test, comparison=dict(status='INCONCLUSIVE')))
        data = report.load(self.root)
        self.assertEqual(report.totals(data.rows), (5, 1, 0, 0))
        self.assertIn('INCONCLUSIVE', report.render(data, 'unknown', '冒烟', 'target'))
        with self.assertRaises(ValueError):
            report.render(data, 'unknown', '冒烟', 'ref')

    def test_disagreement_and_calibration_do_not_inflate_measured_hits(self):
        rows = [dict(group=g, pair='AB', steps=3, errors=0, first_step=None, keys={}) for g in 'ABCDEFGHI']
        test = dict(case={}, label='test', status='MISMATCH', rows=rows, env={})
        for evidence in (dict(kv_differences_vs_A=['B']),
                         dict(calibration=dict(samples=[dict(errors=2, steps=128)])),
                         dict(case='all', disagreements={'model': {'kv': ['A', 'B']}})):
            data = report.paired(dict(target=dict(test, **evidence)))
            self.assertEqual(report.totals(data.rows), (27, 0, 0, 0))
            self.assertEqual(len(data.checks), 1)
            page = report.render(data, 'unknown', '测试', 'target')
            self.assertIn('发现自检异常', page)
            self.assertNotIn('本窗口自检未见异常', page)

    def test_four_round_validation_pagination_and_exclusive_output(self):
        for tag, (seed, reverse) in ROUNDS.items():
            rows = [dict(mode=m, width=w, steps=64, errors=1, seconds=1, hits={'1':['out','kv']},
                         first_step=1, first_seen_ms=5, checkpoints=['out','kv']) for m, w in JOBS]
            cases = [dict(model=m, profile=p, data={}, reference=dict(out={}, kv={}), last_reference={},
                          rows=rows[::-1] if reverse else rows) for m in MODELS for p in ('model','stress')]
            self.write(tag+'/transfer.json', dict(seed=seed, reverse=reverse, status='MISMATCH',
                       steps=64, cases=cases[::-1] if reverse else cases, label='', device='cpu',
                       code='test', models={}, env={}))
        data = report.load(self.root)
        self.assertEqual(report.totals(data.rows), (520*64, 520, 0, 0))
        cmd = [str(self.root), '--phase', '测试', '--role', 'target', '--commit', 'unknown']
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            report.main(cmd)
            with self.assertRaises(SystemExit):
                report.main(cmd)
        page = (self.root/'report.html').read_text(encoding='utf-8')
        self.assertGreater(page.count('<section '), 3)
        self.assertEqual(page.count('<section '), page.count('CPU 缩小图'))
        self.assertIn('out + kv', page)
        self.assertNotIn('https://', page)
        (self.root/'r1/transfer.json').unlink()
        with self.assertRaises(FileNotFoundError):
            report.load(self.root)
