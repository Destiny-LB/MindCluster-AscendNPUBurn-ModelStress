"""Export, working-set behavior and compact reporting. CPU PyTorch only."""
from pathlib import Path
import json
import subprocess
import sys
import tempfile
import unittest

from design import LIMIT, MODES, ORDER, PANELS, matched_groups, pages
from prepare import prepare


class ExportTests(unittest.TestCase):
    def test_export(self):
        with tempfile.TemporaryDirectory() as root:
            dest = Path(root)/'export'
            prepare(dest)
            meta = json.loads((dest/'E016.json').read_bytes())
            plan = meta['plan']
            self.assertEqual(len(plan), 120)
            self.assertEqual(len(set(ORDER)), 120)
            self.assertEqual(meta['smoke_steps'], 2244)
            self.assertEqual(meta['seconds'], 30)
            self.assertEqual(len(plan)*meta['seconds'], 3600)
            self.assertGreater(LIMIT['formal'], 3600)
            self.assertEqual(meta['limits'], LIMIT)
            self.assertEqual(sorted(i for indices, _ in pages(plan) for i in indices), list(range(1, 121)))
            self.assertEqual(len({tuple(sorted((k, v) for k, v in j.items() if k not in ('slot', 'round')))
                                  for j in plan}), 120)
            self.assertEqual(set(PANELS), {(t, seed) for t in (2048, 4096) for seed in (2123, 2124)})
            self.assertEqual(len(list(matched_groups())), 12)
            for i, (indices, _) in enumerate(matched_groups()):
                rows = [plan[n-1] for n in indices]
                self.assertEqual([j['mode'] for j in rows], list(MODES))
                self.assertEqual({(j['tokens'], j['seed']) for j in rows}, {PANELS[i//3]})
                self.assertEqual(rows[0]['model'], 'simplified_'+('dense', 'qwen', 'ds')[i%3])
                self.assertEqual(len({tuple(sorted((k, v) for k, v in j.items()
                                                   if k not in ('slot', 'round', 'mode')))
                                      for j in rows}), 1)
            self.assertEqual([j['path'] for j in plan[9::10]], ['ffn', 'mla', 'ffn']*4)
            subprocess.run([sys.executable, '-B', '-c', CPU_CHECK], cwd=dest, check=True)


CPU_CHECK = """
import json
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
import design, report
from sdc_lab import execution, offline, runner
from sdc_lab.models import working_set as ws
from sdc_lab.report import counters

torch.npu = NS(empty_cache=lambda: None, reset_peak_memory_stats=lambda: None,
               synchronize=lambda: None, max_memory_allocated=lambda: 123)
meta = json.loads(Path('E016.json').read_bytes())
assert all(offline.identity(j) for j in meta['plan'])
assert set(ws.MODES) == set(design.MODES)


class Tiny:
    def __init__(self, tokens, seed):
        self.weights = (torch.ones(4, requires_grad=True),)
        self.x = torch.ones(4, requires_grad=True)
        self.dy = torch.ones(4)

    def run(self):
        out = self.x * self.weights[0]
        grad, = torch.autograd.grad(out, self.weights, self.dy)
        return dict(out=out.detach().bfloat16(), dW=grad.bfloat16())


base = NS(Model=Tiny, INPUTS=('x','dy'), DW=['dW'], FP32=(), KEYS=['out','dW'],
          PARAMETERS={}, PATHS={}, SMOKE_LENGTH=1, LENGTHS=(1,), EXTRA_LENGTHS=(), setup=None)
ws.install({'tiny':base})
spec = base.PATHS['residency']
# Simulate GiB slots using tiny independent tensors.
with patch.object(ws, 'size', return_value=1<<30):
    for mode, (w, x) in ws.MODES.items():
        m = spec.Model(1, 0, path='residency', mode=mode)
        gold = m.run()
        m.prepare_slots(gold)
        assert len(m.ws)==1+w and len(m.xs)==1+x
        for i in range(2*max(w+1, x+1)):
            values = m.run()
            assert not execution.differences(spec, gold, values)
            assert m.block.weights is m.ws[i%(w+1)]
            assert m.block.x is m.xs[i%(x+1)][0]
            assert m.block.dy is m.xs[i%(x+1)][1]
            assert values['out'] is m.xs[i%(x+1)][2]
        assert m.stats()['sweeps']==2
        assert m.stats()['activations_visited']==x+1
        assert m.stats()['weights_visited']==w+1

    # A CPU-only perturbation confined to the second weight slot.
    prepare = ws.WorkingSet.prepare_slots
    def change_second(self, gold):
        prepare(self, gold)
        self.ws[1][0].detach()[0] += 1
    events = {}
    info = dict(counters(), by_model={'tiny':counters()})
    def count():
        info['errors'] += 1
    def emit(kind, **fields):
        events[kind] = fields
    log = NS(info=info, context={'model':'tiny'}, count_error=count, event=emit, digests=None)
    case = NS(tokens=1, seed=0, params=dict(path='residency', mode='W2'))
    with patch.object(ws.WorkingSet, 'prepare_slots', change_second):
        execution.run_case(spec, case, log, seconds=30, smoke=True)
    assert info['errors']==1 and info['steps']==3
    assert events['DETAIL']['case_step']==2
    assert events['CASE_DONE']['checkpoint_errors']=={'out':1}
    assert events['DETAIL']['differences'][0]['count']==1

e = dict(events['CASE_DONE'], mode='W2', kind='CASE_DONE')
card = dict(label='physical-0', role='target', phase='formal', state='MISMATCH',
            summary=dict(errors=1, reference_errors=0, skipped_cases=0), mismatch=[], first=[],
            rows={4:e})
assert not design.audit(card)
e.update(weight_slots=4, sweeps=0)
assert 'D1-W2' in design.audit(card)
card['phase']='smoke'
assert not design.audit(card)
report.compare(None, [card])
html = report.render(meta, [card])
front = html.split('<details>')[0]
assert html.count('<section>') == html.count('横向比较未执行')
assert front.count('<table>')==1 and 'D1-W2×1' in front and 'MISMATCH' in front
assert '完整参数表' not in front and '首错样本' not in front and '<details open' not in html
assert '异常位置' in html and 'P12' in html and '工作集' in html
params = html.split('<summary>完整参数表</summary>')[1]
assert all(params.count('<td>'+tag+'</td>')==1 for tag in design.ORDER)
assert card['comparison']['status']=='NOT_RUN'
"""


if __name__ == '__main__':
    unittest.main()
