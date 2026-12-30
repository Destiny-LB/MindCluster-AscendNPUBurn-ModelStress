"""Model contract tests. The CPU routing test additionally requires PyTorch."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sdc_lab import runner
from sdc_lab.models import simplified_ds as ds


class DSTests(unittest.TestCase):
    def test_model_contract(self):
        args = runner.parse(['--model', 'simplified_ds'])
        self.assertEqual(args.models, ['simplified_ds'])
        self.assertIs(runner.MODELS[args.models[0]], ds)
        self.assertEqual([(j.case.tokens, j.case.seed) for j in args.plan],
                         [(t, s) for t in (128, 512, 2048, 4096) for s in (2123, 2124)])
        self.assertEqual([len(ds.FWD), len(ds.BWD), len(ds.DW)], [16, 20, 10])
        self.assertEqual(len(set(ds.KEYS)), 46)
        self.assertTrue({'d_shared_silu', 'd_swiglu', 'd_gmm1', 'dW1', 'dWs1', 'dWs2'} <= set(ds.KEYS))
        self.assertEqual((ds.EXPERTS, ds.GROUPS, ds.ACTIVE_GROUPS, ds.TOP_K), (256, 8, 4, 8))
        self.assertEqual((ds.QK, ds.VALUE), (192, 128))

    def test_projection_resize_preserves_inputs_and_rotary_channels(self):
        try:
            import torch
        except ImportError:
            self.skipTest('CPU torch unavailable')
        with patch.dict(vars(ds), torch=torch, device='cpu', bf=torch.bfloat16, H=8, HEADS=1), \
                patch.object(torch, 'npu', SimpleNamespace(manual_seed=lambda seed: None), create=True):
            original = ds.Model(8, 2123, experts=64)
            changed = ds.Model(8, 2123, experts=64, q_rank=1535, kv_rank=513, shared_width=511)
            again = ds.Model(8, 2123, experts=64)
        for name in ds.INPUTS:
            self.assertTrue(torch.equal(getattr(original, name), getattr(changed, name)), name)
        for x, y in zip(original.weights, again.weights):
            self.assertTrue(torch.equal(x, y))
        for w in changed.weights:
            self.assertTrue(w.is_leaf and w.requires_grad and w.is_contiguous())
        before, after = original.weights, changed.weights
        self.assertTrue(torch.equal(before[0][:, :1535], after[0]))
        self.assertTrue(torch.equal(before[1][:1535], after[1]))
        self.assertEqual(after[2].size(1), 513 + ds.ROPE)
        self.assertTrue(torch.equal(before[2][:, :512], after[2][:, :512]))
        self.assertTrue(torch.equal(before[2][:, 512:], after[2][:, 513:]))
        self.assertEqual(after[3].size(0), 513)
        self.assertTrue(torch.equal(before[3], after[3][:512]))
        for i in (4, 5, 6, 7):
            self.assertTrue(torch.equal(before[i], after[i]))
        for x, y in zip(before[8].chunk(2, -1), after[8].chunk(2, -1)):
            self.assertTrue(torch.equal(x[:, :511], y))
        self.assertTrue(torch.equal(before[9][:511], after[9]))

    def test_group_selection_and_unbiased_gradients(self):
        try:
            import torch
        except ImportError:
            self.skipTest('CPU torch unavailable')
        # Group 4 has the largest single score but loses on top-two sum.
        # Group 3 qualifies only because of its selection bias.
        scores = torch.full((1, 256), .01)
        scores[0, [0, 1, 32, 33, 64, 65, 96, 97, 128]] = torch.tensor(
            [.90, .89, .80, .79, .70, .69, .40, .39, .99])
        logits = scores.logit().requires_grad_()
        bias = torch.zeros(256)
        bias[96:98] = .20
        with patch.object(ds, 'torch', torch, create=True):
            prob, ids = ds.route(logits, bias)
        selected = [0, 1, 32, 33, 64, 65, 96, 97]
        self.assertEqual(ids.tolist(), [selected])
        expected = scores[:, selected]
        torch.testing.assert_close(prob, 2.5 * expected / expected.sum())
        (prob * torch.arange(8)).sum().backward()
        self.assertEqual(logits.grad[0].nonzero().flatten().tolist(), selected)

    def test_route_uses_case_experts_and_topk(self):
        try:
            import torch
        except ImportError:
            self.skipTest('CPU torch unavailable')
        with patch.object(ds, 'torch', torch, create=True):
            for experts in (64, 128, 256):
                logits = torch.linspace(-2., 2., experts).expand(3, -1)
                for k in (2, 4, 8):
                    weights, ids = ds.route(logits, torch.zeros(experts), k)
                    self.assertEqual(ids.shape, (3, k))
                    self.assertEqual(ids[0].tolist(), list(range(experts-1, experts-k-1, -1)))
                    torch.testing.assert_close(weights.sum(-1), torch.full((3,), ds.ROUTE_SCALE))

    def test_rotary_pairs(self):
        try:
            import torch
        except ImportError:
            self.skipTest('CPU torch unavailable')
        model = ds.Model.__new__(ds.Model)
        model.cos, model.sin = torch.tensor(0.), torch.tensor(1.)
        x = torch.arange(ds.ROPE).float().view(1, 1, 1, -1)
        with patch.object(ds, 'torch', torch, create=True):
            y = model.rope(x)
        torch.testing.assert_close(y[..., ::2], -x[..., 1::2])
        torch.testing.assert_close(y[..., 1::2], x[..., ::2])
