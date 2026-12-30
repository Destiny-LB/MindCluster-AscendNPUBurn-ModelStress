"""Model contract tests. The CPU routing test additionally requires PyTorch."""
import unittest
from unittest.mock import patch

from sdc_lab import runner
from sdc_lab.models import simplified_ds3 as ds


class DS3Tests(unittest.TestCase):
    def test_model_contract(self):
        args = runner.parse(['--model', 'simplified_ds3'])
        self.assertIs(runner.MODELS[args.model], ds)
        self.assertEqual(args.seq_length, [128, 512, 2048, 4096])
        self.assertEqual([len(ds.FWD), len(ds.BWD), len(ds.DW)], [16, 20, 10])
        self.assertEqual(len(set(ds.KEYS)), 46)
        self.assertTrue({'d_shared_silu', 'd_swiglu', 'd_gmm1', 'dW1', 'dWs1', 'dWs2'} <= set(ds.KEYS))
        self.assertEqual((ds.EXPERTS, ds.GROUPS, ds.ACTIVE_GROUPS, ds.TOP_K), (256, 8, 4, 8))
        self.assertEqual((ds.QK, ds.VALUE), (192, 128))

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
