"""CPU contract checks for an isolated E013 export. Run from the source checkout."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from prepare import prepare


class ExportTests(unittest.TestCase):
    def test_targets_only_and_later_reference(self):
        with tempfile.TemporaryDirectory() as root:
            dest = Path(root)/'export'
            prepare(dest)
            meta = json.loads((dest/'E013.json').read_bytes())

            def fixture(label, role='target', phase='formal', rc=124):
                run = dest/label
                run.mkdir()
                (run/'run.json').write_text(json.dumps(dict(commit=meta['commit'], label=label,
                                                           role=role, phase=phase)), encoding='utf-8')
                if rc is not None:
                    (run/'exit.json').write_text(str(rc), encoding='utf-8')

            def report(out, *flags, ok=True):
                r = subprocess.run([sys.executable, '-B', 'report.py', *flags, '--out', out],
                                   cwd=dest, capture_output=True)
                self.assertEqual(r.returncode == 0, ok, r.stderr)
                self.assertEqual((dest/out).exists(), ok)
                if ok:
                    return ((dest/out/'report.html').read_text(encoding='utf-8'),
                            json.loads((dest/out/'compare.json').read_bytes()))

            fixture('first')
            fixture('second', rc=None)
            fixture('smoke', phase='smoke')
            fixture('gold', role='ref')
            html, checks = report('solo', '--targets', 'first')
            self.assertEqual(len(checks), 1)
            self.assertIn('TIMEOUT', html)
            self.assertIn('无金标', html)
            html, checks = report('many', '--targets', 'first', 'second')
            self.assertEqual([c['target_label'] for c in checks], ['first', 'second'])
            self.assertEqual([c['self_status'] for c in checks], ['TIMEOUT', 'INCOMPLETE'])
            self.assertTrue(all(c['status'] == 'NOT_RUN' and c['reason'] == 'NO_REFERENCE'
                                and c['compared_cases'] == 0 for c in checks))
            self.assertEqual(html.count('横向比较未执行'), html.count('<section>'))
            self.assertNotIn('<th>横向</th>', html)
            self.assertIn('<th>有效秒</th>', html)
            self.assertEqual(html.split('<details>')[0].count('<table>'), 1)
            self.assertNotIn('首行为金标', html)
            self.assertNotIn('>PASS<', html)
            for bad in [(), ('--targets',), ('--targets', 'first', 'first'),
                        ('--targets', 'first', 'smoke'), ('--targets', 'gold'), ('--ref', 'first')]:
                report('invalid', *bad, ok=False)
            html, checks = report('later', '--ref', 'gold', '--targets', 'first', 'second')
            self.assertIn('金标 gold', html)
            self.assertIn('<th>横向</th>', html)
            self.assertIn('INCONCLUSIVE', html)
            self.assertNotIn('无金标', html)
            self.assertEqual(len(checks), 2)

    def test_budget_windows_and_timeout(self):
        with tempfile.TemporaryDirectory() as root:
            dest = Path(root)/'export'
            prepare(dest)
            meta = json.loads((dest/'E013.json').read_bytes())
            jobs = meta['plan']
            self.assertEqual(len(jobs), 30)
            self.assertEqual(meta['seconds'] * len(jobs), 900)
            self.assertEqual(meta['smoke_steps'], 1758)
            self.assertEqual(meta['limits'], {'smoke': 180, 'formal': 1080})
            self.assertEqual(len({json.dumps({k: v for k, v in j.items() if k not in ('slot','round')},
                                             sort_keys=True) for j in jobs}), 30)
            self.assertEqual(sum('path' in j for j in jobs[:10]), 4)
            for path in ('ffn','mla','gmm_dx','gmm_dw'):
                group = [j for j in jobs[10:] if j['path'] == path]
                self.assertEqual(sorted(j['window'] for j in group), [1, 8, 16, 32, 64])
                self.assertEqual(len({tuple(sorted((k,v) for k,v in j.items() if k not in ('window','slot')))
                                      for j in group}), 1)
            # Never invoke the actual accelerator in this test.
            (dest/'main.py').write_text('import time; time.sleep(5)', encoding='utf-8')
            for role in ('ref','target'):
                result = subprocess.run([sys.executable, '-B', '-c',
                    'import argparse, experiment as e; e.LIMIT["formal"]=0.05; '
                    f'raise SystemExit(e.run(argparse.Namespace(role="{role}", label="{role}", '
                    f'device=0, phase="formal", output=e.Path("{role}"))))'], cwd=dest)
                self.assertEqual(result.returncode, 124)
            subprocess.run([sys.executable, '-B', 'report.py', '--ref', 'ref', '--targets', 'target',
                            '--out', 'html'], cwd=dest, check=True)
            html = (dest/'html/report.html').read_text(encoding='utf-8')
            self.assertIn('TIMEOUT', html)
            self.assertIn('W20', html)
            self.assertNotIn('>PASS<', html)


if __name__ == '__main__':
    unittest.main()
