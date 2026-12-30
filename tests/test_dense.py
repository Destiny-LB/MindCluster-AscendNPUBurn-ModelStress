"""Hardware-independent checks plus an opt-in device vs. CPU reference test."""
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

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

    def test_small_cpu_graphs(self):
        try:
            import torch
        except ImportError:
            self.skipTest('CPU graph verification requires torch')
        bf = torch.bfloat16
        calls = []

        def fused(q, k, v, heads, layout, **kwargs):
            calls.append((heads, k.size(1), v.size(1), layout))
            self.assertTrue(torch.equal(kwargs['atten_mask'], torch.ones(8, 8).triu(1).bool()))
            ctx = torch.nn.functional.scaled_dot_product_attention(
                q.float(), k.float().expand_as(q), v.float().expand_as(q), is_causal=True)
            return (ctx.to(bf),)

        env = dict(torch=torch, device='cpu', bf=bf, H=32, HEADS=4, D=8,
                   tn=SimpleNamespace(npu_fusion_attention=fused))
        with patch.dict(vars(dense), env), patch.object(
                torch, 'npu', SimpleNamespace(manual_seed=lambda seed: None), create=True):
            base = dense.Model(8, 2123, ffn_width=47)
            q, k, v = base.weights[0].chunk(3, -1)
            for case in expand(dense, [128], [2123], attention=['mha', 'mqa', 'explicit'],
                               norm=['rmsnorm', 'layernorm']):
                mode, norm = case.params['attention'], case.params['norm']
                with self.subTest(attention=mode, norm=norm):
                    block = dense.Model(8, 2123, ffn_width=47, attention=mode, norm=norm)
                    kv = 8 if mode == 'mqa' else 32
                    expected = torch.cat((q, k[:, :kv], v[:, :kv]), -1)
                    self.assertTrue(torch.equal(block.weights[0], expected))
                    self.assertTrue(torch.equal(block.x, base.x) and torch.equal(block.dy, base.dy))
                    calls.clear()
                    ref = block.run()
                    self.assertEqual(calls, [] if mode == 'explicit' else [(4, kv // 8, kv // 8, 'BNSD')])
                    self.assertEqual(ref['dWqkv'].shape, expected.shape)
                    self.assertEqual(set(ref), set(dense.KEYS))
                    repeat = block.run()
                    for key, value in ref.items():
                        self.assertTrue(torch.isfinite(value).all(), key)
                        self.assertEqual(value.dtype, torch.float32 if key in dense.FP32 else bf)
                        self.assertTrue(torch.equal(value, repeat[key]), key)
                    for branch in ('d_norm1_input', 'd_norm2_input'):
                        self.assertTrue(torch.equal(ref[branch + '_fp32'].to(bf), ref[branch]))
                    if norm == 'layernorm':
                        for x, weight, key in ((block.x, expected, 'Q'),
                                               (block.x + ref['proj'], block.weights[2], 'gate_up')):
                            y = torch.nn.functional.layer_norm(x.float(), (32,), eps=1e-6)
                            self.assertTrue(torch.equal((y.to(bf) @ weight)[:, :ref[key].size(1)], ref[key]))
                    if mode == 'explicit':
                        # Cross-check the explicit path against causal attention in FP32.
                        k_heads = ref['K'].reshape(1, 8, 4, 8).transpose(1, 2)
                        v_heads = ref['V'].reshape(1, 8, 4, 8).transpose(1, 2)
                        ctx = torch.nn.functional.scaled_dot_product_attention(
                            ref['Q_rope'].float(), block.rope(k_heads).float(), v_heads.float(), is_causal=True)
                        torch.testing.assert_close(ref['attention'].float(), ctx.transpose(1, 2).reshape(8, 32),
                                                   atol=.002, rtol=.01)
                        self.assertTrue(torch.equal(ref['attention'][0], ref['V'][0]))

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
