"""Run with CPU PyTorch. These tests never initialize a device."""
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from design import ORDER, TARGET, extra_pages
from prepare import prepare


class ExportTests(unittest.TestCase):
    def test_plan_and_clock(self):
        with tempfile.TemporaryDirectory() as root:
            dest = Path(root)/'export'
            prepare(dest)
            meta = json.loads((dest/'E015.json').read_bytes())
            self.assertEqual(meta['smoke_steps'], 669)
            self.assertEqual(len(meta['plan']), 30)
            self.assertEqual(len(set(ORDER)), 30)
            self.assertEqual(TARGET*30, 897)
            by_tag = dict(zip(ORDER, meta['plan']))
            for i in range(1, 10):
                a, b, c = [by_tag[f'{mode}{i:02}'] for mode in 'ABC']
                self.assertEqual((b['path'], c['path']), ('inputs', 'joint'))
                self.assertEqual((b['window'], c['window']), (3, 3))
                self.assertEqual({a['round'], b['round'], c['round']}, {1, 2, 3})
                for job in (b, c):
                    self.assertEqual({k: v for k, v in job.items() if k not in ('round', 'path', 'window')},
                                     {k: v for k, v in a.items() if k != 'round'})
            for i in range(0, 30, 10):
                self.assertEqual(Counter(k[0] for k in ORDER[i:i+10]), dict(A=3, B=3, C=3, D=1))
            self.assertEqual([(by_tag[k]['path'], by_tag[k]['precision'], by_tag[k]['hidden'])
                              for k in ('D01', 'D02', 'D03')],
                             [('ffn', 'fp16', 8192), ('mla', 'fp16', 12288), ('ffn', 'fp16', 4096)])
            # Exercise the actual exported comparison and reporting code with tiny CPU tensors.
            subprocess.run([sys.executable, '-B', '-c', CPU_CHECK], cwd=dest, check=True)

    def test_per_state_counting(self):
        data = []
        rows = {ORDER.index('C01')+1: dict(kind='CASE_DONE', case_steps=15, case_errors=3,
                    error_signatures=[dict(keys=['d1_out', 'd1_dx'], count=1),
                                      dict(keys=['d3_out'], count=2)]),
                ORDER.index('B01')+1: dict(kind='CASE_SKIPPED')}
        extra_pages(lambda title, head, body, note: data.append(body),
                    [dict(label='test', state='UNSTABLE_REFERENCE', rows=rows)])
        self.assertEqual(data[0][0][4:8], ['—', '—', '1／1', 3])
        self.assertEqual(data[1], [['test', 'C01', 5, 1, 0, 2, 3]])


CPU_CHECK = """
import json
from pathlib import Path
from types import SimpleNamespace as NS
import torch
from sdc_lab import execution, offline, runner
from sdc_lab.models import replay
from sdc_lab.report import counters

torch.npu = NS(reset_peak_memory_stats=lambda: None, max_memory_allocated=lambda: 123)
jobs = runner.parse(['--model','all','--suite','rotation']).plan
assert all(offline.identity(j.describe()) for j in jobs)

class Tiny:
    def __init__(self, t, seed):
        self.calls = 0
        self.x = seed // 10000
        self.dy = seed
        self.bias = seed
        self.weights = (seed,)
    def run(self):
        self.calls += 1
        # Only the second state of the first measured cycle differs, on two keys.
        v = self.x + (self.calls == 4 and self.x == 1)
        x = torch.tensor([v]*4, dtype=torch.bfloat16)
        return dict(out=x, dW=x.clone())

base = NS(setup=None, Model=Tiny, INPUTS=('x','dy','bias'), DW=['dW'], FP32=(),
          KEYS=['out','dW'], PARAMETERS={}, PATHS={}, SMOKE_LENGTH=1, LENGTHS=(1,), EXTRA_LENGTHS=())
replay.install({'tiny':base})
for path in ('inputs','joint'):
    spec = base.PATHS[path]
    model = spec.Model(1, 0, path=path, window=3)
    assert model.weights == ((0,0,0) if path=='inputs' else (0,10000,20000))
    assert all(m.bias == 0 for m in model.models)
    events = {}
    info = dict(counters(), by_model={'tiny':counters()})
    def count():
        info['errors'] += 1
    def emit(kind, **fields):
        events[kind] = fields
    report = NS(info=info, context={'model':'tiny'}, count_error=count, event=emit, digests=None)
    case = NS(tokens=1, seed=0, params=dict(path=path, window=3))
    execution.run_case(spec, case, report, seconds=30, smoke=True)
    assert info['errors']==1 and info['steps']==9
    assert events['DETAIL']['case_step']==2
    assert events['CASE_DONE']['checkpoint_errors']=={'d2_out':1, 'd2_dW':1}
    assert events['CASE_DONE']['error_signatures']==[dict(keys=['d2_out','d2_dW'],count=1)]
    assert all(d['count']==4 for d in events['DETAIL']['differences'])
"""


if __name__ == '__main__':
    unittest.main()
