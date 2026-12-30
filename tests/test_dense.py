"""Hardware-independent checks plus an opt-in device vs. CPU reference test."""
import os
import unittest

from sdc_lab.cases import expand
from sdc_lab.models import MODELS, simplified_dense as dense


class DenseTests(unittest.TestCase):
    def test_contract(self):
        self.assertIs(MODELS['simplified_dense'], dense)
        self.assertEqual(dense.HEADS * dense.D, dense.H)
        self.assertEqual(dense.REQUIRED, ('npu_fusion_attention',))
        self.assertEqual([len(dense.FWD), len(dense.BWD), len(dense.DW)], [10, 14, 4])
        self.assertEqual(len(set(dense.KEYS)), 28)
        self.assertEqual(len(expand(dense)), 8)
        for lengths, seeds in [([], [1]), ([128], []), ([17], [1]), ([512], [-1])]:
            with self.assertRaises(ValueError):
                expand(dense, lengths, seeds)

    @unittest.skipUnless(os.getenv('DENSE_TEST_DEVICE'), 'Set DENSE_TEST_DEVICE for NPU verification')
    def test_dense_reference(self):
        import torch
        from sdc_lab.compare import differences, nonfinite_keys

        dense.setup(int(os.environ['DENSE_TEST_DEVICE']))
        block = dense.Model(128, 2123)
        actual = block.run()
        self.assertEqual(nonfinite_keys(dense.KEYS, actual), [])
        self.assertEqual(differences(dense, actual, block.run()), [])

        def cpu(t):
            return t.detach().cpu().float().requires_grad_()

        x = cpu(block.x)
        weights = tuple(cpu(w) for w in block.weights)
        wqkv, wo, wgu, wd = weights

        def norm(y):
            return y / torch.sqrt((y ** 2).mean(-1, keepdim=True) + 1e-6)

        q, k, v = [(norm(x) @ w).view(128, dense.HEADS, dense.D).transpose(0, 1)
                   for w in wqkv.chunk(3, dim=1)]
        freq = 10000. ** (-torch.arange(0, dense.D, 2).float() / dense.D)
        angle = torch.outer(torch.arange(128).float(), freq)

        def rotate(z):
            a, b = z.chunk(2, -1)
            return torch.cat([a * angle.cos() - b * angle.sin(),
                              b * angle.cos() + a * angle.sin()], -1)

        scores = rotate(q) @ rotate(k).transpose(-2, -1) / dense.D ** .5
        scores = scores.masked_fill(torch.ones(128, 128).triu(1).bool(), -torch.inf)
        context = (scores.softmax(-1) @ v).transpose(0, 1).reshape(128, dense.H)
        h = x + context @ wo
        gate, up = (norm(h) @ wgu).chunk(2, -1)
        out = h + (gate.sigmoid() * gate * up) @ wd
        gradients = torch.autograd.grad(out, (x,) + weights, block.dy.cpu().float())
        for key, reference in zip(['out', 'dx'] + dense.DW, (out,) + gradients):
            err = (actual[key].cpu().float() - reference.detach()).norm() / reference.detach().norm()
            print(key, 'relative L2 vs FP32:', float(err))
            # Validation only. Operational SDC checks use exact comparison.
            self.assertLess(float(err), .05, key)
