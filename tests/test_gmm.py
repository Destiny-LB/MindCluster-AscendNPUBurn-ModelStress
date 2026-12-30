"""Qwen GMM1 paths: saved plans, gradient isolation and layout constraints."""
import contextlib
import io
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from sdc_lab import compare, offline, runner
from sdc_lab.models import _moe, simplified_qwen as qwen


class GMMTests(unittest.TestCase):
    def test_baseline_and_replay(self):
        plan = runner.parse(['--model', 'all', '--suite', 'baseline']).plan
        jobs = [j for j in plan if j.model == 'simplified_qwen' and 'path' in j.case.params]
        self.assertEqual([plan.index(j) + 1 for j in jobs], [14, 23])
        for job, expected in zip(jobs, [('gmm_dx', 512, 128), ('gmm_dw', 2048, 16)]):
            c = job.case
            self.assertEqual((c.params['path'], c.tokens, c.params['experts']), expected)
            self.assertEqual((c.params['topk'], c.params['expert_width'], c.params['window']), (8, 768, 64))
            args = ['--model', job.model, '--seed', str(c.seed), '--seq-length', str(c.tokens)]
            for key, value in c.params.items():
                args.extend(['--' + key.replace('_', '-'), str(value)])
            replay, = runner.parse(args).plan
            self.assertEqual(offline.identity(job.describe()), offline.identity(replay.describe()))

    def test_preflight(self):
        for args in (['--model', 'simplified_ds', '--path', 'gmm_dx'],
                     ['--model', 'simplified_qwen', '--experts', '16'],
                     ['--model', 'simplified_qwen', '--path', 'gmm_dw', '--experts', '128', '--window', '64'],
                     ['--model', 'simplified_qwen', '--path', 'gmm_dx', '--precision', 'fp16']):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                runner.parse(args)

    def test_per_step_gradients(self):
        try:
            import torch
        except ImportError:
            self.skipTest('CPU torch unavailable')

        # Two experts receive different row counts. Match the NPU grouping contract.
        def grouped(xs, ws, *, group_list, group_type, **kwargs):
            x, w = xs[0], ws[0]
            self.assertEqual(group_list.tolist(), [2, 5])
            if group_type == 2:
                return [torch.stack((x[:, :2] @ w[:2], x[:, 2:] @ w[2:]))]
            return [torch.cat((x[:2] @ w[0], x[2:] @ w[1]))]

        def merge(y, idx, probs):
            return y * probs

        tn = SimpleNamespace(npu_grouped_matmul=grouped, npu_moe_token_unpermute=merge)
        env = (torch, tn, 'cpu', torch.bfloat16, {})
        with patch.object(_moe, 'init_npu', return_value=env):
            gmm = _moe.init_moe(0)[4]
        gen = torch.Generator().manual_seed(91)
        def draw(*shape):
            return torch.randn(*shape, generator=gen).bfloat16()

        z, groups = draw(5, 8), torch.tensor([2, 5])
        dispatch = (z, groups, draw(5, 8), None, draw(5, 1))
        for path, target in [('gmm_dx', 'd_permuted'), ('gmm_dw', 'dW1')]:
            with self.subTest(path=path), patch.dict(vars(qwen), torch=torch, tn=tn, GMM=gmm):
                spec = qwen.PATHS[path]
                m = spec.Model.__new__(spec.Model)
                m.weight_grad = path == 'gmm_dw'
                m.w1, m.w2, m.dy = draw(2, 8, 12), draw(2, 6, 8), draw(5, 8)
                m.block = SimpleNamespace(combine=qwen.Model.combine)
                m.window = 8
                m._dispatch = lambda: tuple(t.detach() if t is not None else None for t in dispatch)
                ref = m.run()
                self.assertEqual(compare.window_differences(spec, ref, list(m.run_window())), [[]] * 8)
                original = m._backward
                def vary(*args):
                    row = original(*args)
                    if hook.call_count == 5:
                        row['d_gmm1'] = torch.zeros_like(row['d_gmm1'])
                    return row
                with patch.object(m, '_backward', side_effect=vary) as hook:
                    rows = list(m.run_window())
                hits = compare.window_differences(spec, ref, rows)
                self.assertEqual(hits, [[]] * 4 + [['d_gmm1', target]] + [[]] * 3)
                self.assertEqual(rows[4][target].count_nonzero().item(), 0)
