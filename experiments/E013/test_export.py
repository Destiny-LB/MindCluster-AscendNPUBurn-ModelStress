"""CPU contract checks for an isolated E013 export. Run from the source checkout."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from prepare import prepare


class ExportTests(unittest.TestCase):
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
