"""DS MLA projection path. Device-independent plans and small CPU graphs."""
import contextlib
import io
import unittest
from unittest.mock import patch

from sdc_lab import compare, digests, offline, runner
from sdc_lab.models import _ds_mla as mla

DS = 'simplified_ds'


class MLATests(unittest.TestCase):
    def test_baseline_and_replay(self):
        plan = runner.parse(['--model', 'all', '--suite', 'baseline']).plan
        jobs = [j for j in plan if j.case.params.get('path') == 'mla']
        self.assertEqual([plan.index(j) + 1 for j in jobs], [12, 18])
        self.assertEqual([(j.case.params['precision'], j.case.params['profile']) for j in jobs],
                         [('fp16', 'unit'), ('bf16', 'scaled')])
        for job in jobs:
            case = job.case
            self.assertEqual((case.tokens, case.params['hidden'], case.params['window']), (8192, 12288, 64))
            flags = ['--model', DS, '--seq-length', str(case.tokens), '--seed', str(case.seed)]
            for k, v in case.params.items():
                flags.extend(['--' + k, str(v)])
            replay, = runner.parse(flags).plan
            self.assertEqual(offline.identity(job.describe()), offline.identity(replay.describe()))

    def test_invalid_combinations(self):
        for flags in (['--model', 'simplified_dense'], ['--model', DS, '--experts', '64'],
                      ['--model', DS, '--precision', 'fp32'], ['--model', DS, '--window', '63'],
                      ['--model', DS, '--suite', 'baseline']):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                runner.parse(['--path', 'mla', *flags])

    def test_per_step_gradients_and_evidence(self):
        try:
            import torch
        except ImportError:
            self.skipTest('CPU torch unavailable')
        for p, profile in [('fp16', 'unit'), ('bf16', 'scaled')]:
            with self.subTest(precision=p), patch.dict(vars(mla), torch=torch, device='cpu',
                                                       RANK=16, ROPE=4, EXPANDED=32):
                model = mla.Model(8, 23, path='mla', hidden=32, precision=p, profile=profile, window=8)
                ref = model.run()
                self.assertEqual(ref['kv_proj'].shape, (8, 20))
                self.assertEqual(ref['kv'].shape, (8, 32))
                self.assertEqual(ref['k_rope'].shape, (8, 4))
                self.assertEqual(ref['dWkva'].shape, (32, 20))
                self.assertTrue(all(not value.requires_grad for value in ref.values()))
                self.assertEqual(compare.nonfinite_keys(mla.KEYS, ref), [])
                self.assertIs(digests.inputs(mla, model)['weight.Wkva'], model.kva)
                rows = list(model.run_window())
                self.assertEqual(compare.window_differences(mla, ref, rows), [[]] * 8)

                # Change one upstream gradient in the CPU test only. Its own
                # weight gradient must follow, leaving the other seven intact.
                original = model._backward
                def vary(raw):
                    row = original(raw)
                    if hook.call_count == 4:
                        row['d_kv_proj'] = torch.zeros_like(row['d_kv_proj'])
                    return row
                with patch.object(model, '_backward', side_effect=vary) as hook:
                    rows = list(model.run_window())
                hits = compare.window_differences(mla, ref, rows)
                self.assertEqual(hits, [[]] * 3 + [['d_kv_proj', 'dWkva']] + [[]] * 4)
                self.assertEqual(rows[3]['dWkva'].count_nonzero().item(), 0)
                a = torch.zeros_like(ref['dWkva'])
                b = a.clone()
                b[-1, -1] = -0.
                self.assertEqual(compare.differences(mla, dict(ref, dWkva=a), dict(ref, dWkva=b)), ['dWkva'])
                detail = compare.mismatch_details(mla, 'dWkva', a, b)
                self.assertEqual((detail['count'], detail['first']['index']), (1, [31, 19]))
                self.assertEqual(detail['first']['xor'], '8000')
