"""CPU tests for the E014 plan, input patterns, and incomplete-run reporting."""
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from design import ORDER, extra_pages, pages
from patterns import PATTERNS, transform
from prepare import prepare


class ExportTests(unittest.TestCase):
    def test_schedule(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)/'export'
            prepare(dest)
            meta = json.loads((dest/'E014.json').read_bytes())
            jobs = meta['plan']
            self.assertEqual(len(jobs), 30)
            self.assertEqual(meta['seconds'] * len(jobs), 900)
            self.assertEqual(meta['smoke_steps'], 3840)
            self.assertEqual(Counter(k[0] for k in ORDER), dict(B=4, F=12, M=8, Q=6))
            self.assertEqual({i for indices, _ in pages(jobs) for i in indices}, set(range(1, 31)))

            def config(job, omit=()):
                return tuple(sorted((k, v) for k, v in job.items()
                                    if k not in ('round', 'slot', *omit)))

            self.assertEqual(len({config(j) for j in jobs}), 30)
            controls = []
            for p in (dest/'cases').glob('*/baseline.json'):
                controls.extend(config(dict(j, model=p.parent.name, pattern='normal'))
                                for j in json.loads(p.read_bytes())['rounds'][0] if 'window' in j)
            self.assertEqual(len(controls), 7)
            self.assertCountEqual(controls, [config(jobs[i-1]) for i in pages(jobs)[0][0]])
            for tag, n in [('F', 3), ('M', 2), ('Q', 2)]:
                rows = [j for j, k in zip(jobs, ORDER) if k.startswith(tag)]
                self.assertEqual(len({config(j, ('pattern',)) for j in rows}), n)
                self.assertEqual(Counter(j['pattern'] for j in rows),
                                 dict.fromkeys(PATTERNS[:3] if tag == 'Q' else PATTERNS, n))
            subprocess.run([sys.executable, '-B', '-c',
                            'import experiment; from sdc_lab.offline import identity; '
                            'assert all(identity(j) for j in experiment.json.loads(experiment.META.read_bytes())["plan"])'],
                           cwd=dest, check=True)
            for role in ('ref', 'target'):
                path = dest / role
                path.mkdir()
                (path/'run.json').write_text(json.dumps(dict(commit=meta['commit'], role=role,
                                                            label=role, phase='formal')))
                (path/'exit.json').write_text('124')
            subprocess.run([sys.executable, '-B', 'report.py', '--ref', 'ref', '--targets', 'target',
                            '--out', 'html'], cwd=dest, check=True)
            html = (dest/'html/report.html').read_text(encoding='utf-8')
            for tag in (*ORDER, 'TIMEOUT', 'INCONCLUSIVE', 'E014'):
                self.assertIn(tag, html)
            self.assertNotIn('>PASS<', html)
            self.assertNotIn('E013', html)

    def test_original_vs_new(self):
        # Count by case ID even with interleaving, skipped references and partial cards.
        rows = {i: dict(kind='CASE_DONE', case_errors=0) for i in range(1, 31)}
        for tag, count in [('Q01', 3), ('F09', 4), ('F10', 11), ('M03', 5)]:
            rows[ORDER.index(tag)+1]['case_errors'] = count
        rows[ORDER.index('Q02')+1] = dict(kind='CASE_SKIPPED')
        rows.pop(ORDER.index('F12')+1)
        table = []
        extra_pages(lambda title, header, data, note: table.extend(data),
                    [dict(label='test', rows=rows), dict(label='missing', rows={})])
        self.assertEqual(table[0], ['test', '6／7', 7, 2, 'Q01 F09', '22／23', 16, 2, 'M03 F10'])
        self.assertEqual(table[1][2:5], ['—'] * 3)
        self.assertEqual(table[1][6:], ['—'] * 3)

    def test_patterns(self):
        import torch
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            x = torch.linspace(-2, 2, 32*64).reshape(32, 64).to(dtype)
            self.assertIs(transform(x, 'normal'), x)
            for pattern in PATTERNS[1:]:
                y = transform(x, pattern)
                self.assertEqual(y.dtype, x.dtype)
                self.assertTrue(torch.equal(y, transform(x, pattern)))
                self.assertTrue((y.float().square().mean(-1).sub(1).abs() < .01).all())
                self.assertTrue((x*y >= 0).all())
                if pattern == 'sparse':
                    self.assertTrue(((y != 0).sum(dim=0) == 2).all())
                elif pattern == 'mixed':
                    self.assertEqual(y.abs().unique().numel(), 2)


if __name__ == '__main__':
    unittest.main()
