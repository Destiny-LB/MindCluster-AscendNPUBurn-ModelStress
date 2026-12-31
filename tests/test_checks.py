"""Checkpoint precision, exact comparisons and reference arbitration."""
import contextlib
from functools import partial
import io
import itertools
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from sdc_lab import execution, runner
from sdc_lab.compare import differences, mismatch_details, nonfinite_keys
from sdc_lab.models import MODELS

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, 'Requires CPU torch')
class TensorTests(unittest.TestCase):
    def test_reference_uses_whole_finite_snapshots(self):
        class Spec:
            KEYS = ('x', 'grad')
            DW = ('grad',)
            FP32 = ()
        def sample(x, w):
            return dict(x=torch.tensor([x], dtype=torch.bfloat16),
                        grad=torch.full((1, 4), w, dtype=torch.bfloat16))
        a, b, c = sample(1, 2), sample(2, 1), sample(1, 1)
        invalid = sample(float('inf'), 1)
        for seq, pair, expected in [
                ([a, b, a], 'AC', a), ([a, b, b], 'BC', b),
                ([a, b, c], None, None),  # per-key voting would incorrectly choose c
                ([invalid, b, b], 'BC', b), ([a, invalid, a], 'AC', a),
                ([a, b, invalid], None, None), ([invalid]*3, None, None)]:
            model = MagicMock()
            model.run.side_effect = seq
            report = MagicMock()
            chosen, actual = execution.establish_reference(Spec, model, report)
            self.assertIs(chosen, expected)
            self.assertEqual(actual, pair)
            report.count_error.assert_called_once_with(reference=True)

    def test_all_models_with_reference_faults(self):
        """Introduce controlled differences and exercise the full comparison and event path."""
        counter = itertools.count(1)

        def build(spec, *args, **kwargs):
            case = next(counter)
            calls = itertools.count(1)

            def run():
                # First case: no consensus. Second: B and C agree.
                # Third: all measured steps differ, with a new checkpoint after step one.
                i = next(calls)
                value = {1: {2: 1, 3: 2}, 2: {2: 1}, 3: {4: 1, 5: 1, 6: 1}}.get(case, {}).get(i, 0)
                result = {k: torch.zeros(4, dtype=torch.float32 if k in spec.FP32 else torch.bfloat16)
                          for k in spec.KEYS}
                result['loss'] = torch.tensor(3.)
                result[spec.DW[0]][-1] = value
                if case == 3 and i >= 5:
                    result[spec.DW[1]][0] = 1
                return result

            return MagicMock(run=run, weights=())

        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            stack.enter_context(patch.object(sys, 'argv', [
                'main.py', '--model', 'all', '--scope', 'full', '--seed', '17', '23', '--smoke', '--no-digest', '--output', tmp]))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            for spec in MODELS.values():
                stack.enter_context(patch.object(spec, 'setup', return_value={'missing_ops': []}))
                stack.enter_context(patch.object(spec, 'build', side_effect=partial(build, spec)))
            self.assertEqual(runner.main(), 3)
            path, = Path(tmp).iterdir()
            s = json.loads((path/'summary.json').read_text())
            events = [json.loads(line) for line in (path/'events.jsonl').read_text().splitlines()]
            self.assertEqual((s['planned_cases'], s['cases'], s['skipped_cases'], s['steps']), (6, 5, 1, 15))
            self.assertEqual([s['by_model'][m]['errors'] for m in MODELS], [0, 0, 3])
            self.assertEqual((s['reference_errors'], s['errors'], s['total_errors']), (2, 3, 5))
            self.assertEqual([e['pair'] for e in events if e['kind']=='REFERENCE_ARBITRATION'], [None, 'BC'])
            self.assertEqual([e['case'] for e in events if e['kind']=='CASE_DONE'], list(range(2, 7)))
            self.assertEqual([e['case'] for e in events if e['kind']=='MISMATCH'], [3])
            self.assertEqual([e['case'] for e in events if e['kind']=='DETAIL'], [1, 2, 3])
            third = next(e for e in events if e['kind']=='CASE_DONE' and e['case']==3)
            k1, k2 = MODELS[third['model']].DW[:2]
            self.assertEqual(third['checkpoint_errors'], {k1: 3, k2: 2})
            self.assertEqual(third['error_signatures'], [
                {'keys': [k1, k2], 'count': 2}, {'keys': [k1], 'count': 1}])
            self.assertEqual((third['case_errors'], third['max_error_streak']), (3, 3))

    def test_norm1_gradient_precision_and_residual(self):
        from sdc_lab.models._common import Checkpoints, rms_norm
        x = torch.tensor([[1., 2., -3., 4.]], dtype=torch.bfloat16, requires_grad=True)
        dy = torch.tensor([[1., 2., 3., 4.]], dtype=x.dtype)
        a = x.detach().float().requires_grad_()
        grad, = torch.autograd.grad(rms_norm(a, x.dtype), a, dy)
        keys = ['dx', 'd_norm1', 'd_norm1_input_fp32', 'd_norm1_input']
        capture = Checkpoints([], keys)
        out = x + capture.norm1(x, x.dtype)
        values = capture.values
        values['dx'], = torch.autograd.grad(out, x, dy)
        rounded = grad.bfloat16()
        self.assertFalse(torch.equal(grad, rounded.float()))
        for key, expected in zip(keys, [dy + rounded, dy, grad, rounded]):
            self.assertEqual(values[key].dtype, expected.dtype)
            self.assertTrue(torch.equal(values[key], expected), key)

    def test_norm2_branch_excludes_residual(self):
        from sdc_lab.models._common import Checkpoints, rms_norm
        h = torch.tensor([[1., 2., -3., 4.]], dtype=torch.bfloat16, requires_grad=True)
        dy = torch.tensor([[1., 2., 3., 4.]], dtype=h.dtype)
        branch, = torch.autograd.grad(rms_norm(h, h.dtype), h, dy)
        capture = Checkpoints([], ['dx', 'd_norm2', 'd_norm2_input'])
        out = h + capture.norm2(h, h.dtype)
        values = capture.values
        values['dx'], = torch.autograd.grad(out, h, dy)
        self.assertTrue(torch.equal(values['d_norm2_input'], branch))
        self.assertTrue(torch.equal(values['d_norm2'], dy))
        self.assertTrue(torch.equal(values['dx'], branch + dy))

    def test_mixed_precision_details(self):
        class Spec:
            KEYS = ['router', 'router_scores']
            FP32 = ('router_scores',)
            DW = ()
        ref = dict(router=torch.ones(2, 3, dtype=torch.bfloat16),
                   router_scores=torch.ones(2, 3, dtype=torch.float32))
        for key, raw, expected in [('router', torch.int16, '3f80'),
                                   ('router_scores', torch.int32, '3f800000')]:
            got = {k: v.clone() for k, v in ref.items()}
            got[key].view(raw)[1, 2] += 1
            self.assertEqual(differences(Spec, ref, got), [key])
            info = mismatch_details(Spec, key, ref[key], got[key])
            self.assertEqual(info['count'], 1)
            self.assertEqual(info['dtype'], str(ref[key].dtype))
            first = info['first']
            self.assertEqual(first['index'], [1, 2])
            self.assertEqual(first['expected_hex'], expected)
            self.assertEqual(first['actual_hex'], expected[:-1] + '1')
            self.assertEqual(first['xor'], '1'.zfill(len(expected)))
        got['router_scores'][0, 0] = float('nan')
        self.assertEqual(nonfinite_keys(Spec.KEYS, got), ['router_scores'])
        with self.assertRaisesRegex(RuntimeError, 'router_scores'):
            differences(Spec, ref, dict(ref, router_scores=ref['router_scores'].bfloat16()))

    def test_packed_gradient_row_boundaries(self):
        class Spec:
            KEYS = DW = ['grad']
            FP32 = ()
        for shape in ((2, 6), (3, 5)):
            ref = torch.zeros(shape, dtype=torch.bfloat16)
            for pos in ((0, shape[1]-1), (1, 0), (shape[0]-1, shape[1]-1)):
                got = ref.clone()
                got[pos] = -0.0
                self.assertEqual(differences(Spec, {'grad':ref}, {'grad':got}), ['grad'])
                detail = mismatch_details(Spec, 'grad', ref, got)
                self.assertEqual((detail['count'], detail['first']['index']), (1, list(pos)))
