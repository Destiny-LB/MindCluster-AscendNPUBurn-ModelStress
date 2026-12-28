"""Independently verify the saved design, precision controls and checkpoint visibility."""
import contextlib
import io
import itertools
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sdc_lab import compare, digests, offline, runner
from sdc_lab.models import projection as p, resolve


class DesignTests(unittest.TestCase):
    def test_mla_coverage(self):
        rows = [j.describe() for j in runner.parse(['--suite', 'mla_coverage']).plan]
        self.assertEqual(len(rows), 12)
        self.assertEqual(len({offline.identity(r) for r in rows}), 12)
        self.assertEqual({(r['model'], r['tokens'], r['width']) for r in rows}, {('mla_projection', 8192, 576)})
        self.assertEqual({r['profile'] for r in rows}, set(p.MLA_PROFILES))
        self.assertEqual({r['seed'] for r in rows}, {2123, 2136})
        self.assertEqual(len({(r['precision'], r['hidden']) for r in rows}), 9)
        self.assertEqual([(r['precision'], r['profile'], r['hidden']) for r in rows], [
            ('fp16', 'unit', 12288), ('fp16', 'sp10raw', 12288), ('bf16', 'unit', 12288),
            ('hf32', 'unit', 12288), ('hf32', 'sp10raw', 12288), ('hf32', 'unit', 12289),
            ('fp32', 'normal', 12288), ('fp32', 'normal', 12287), ('fp16', 'positive', 12289),
            ('bf16', 'tail', 12287), ('fp32', 'inv6', 12289), ('fp32', 'inv-6', 12289)])
        for change in (dict(profile='small', hidden=12287), dict(profile='model'), dict(hidden=12290),
                       dict(model='ffn_block', tokens=4096, hidden=4096, width=11056)):
            with self.assertRaises(ValueError):
                offline.identity(dict(rows[0], **change))

    def test_scaling_plan(self):
        jobs = runner.parse(['--suite', 'ffn_scaling']).plan
        self.assertEqual([j.case.params['profile'] for j in jobs],
                         ['sigma1', 'sigma3', 'sigma8', 'sigma1_dy64', 'sigma8_dy_div64'])
        for j in jobs:
            row = j.describe()
            offline.identity(row)
            self.assertEqual((j.model, row['precision'], row['seed']), ('ffn_block', 'fp32', 2123))
            self.assertEqual((row['tokens'], row['hidden'], row['width']), p.LARGE)
        with self.assertRaises(ValueError):
            offline.identity(dict(row, precision='bf16'))
        with self.assertRaises(ValueError):
            offline.identity(dict(row, model='linear_probe'))

    def test_pairwise_balance(self):
        plan = runner.parse(['--suite', 'projection']).plan
        self.assertEqual(len(plan), 16)
        rows = []
        for job in plan:
            row = job.describe()
            geometry = (job.model, row['tokens'], row['hidden'], row['width'])
            rows.append((geometry, row['precision'], row['profile'], row['seed']))
            offline.identity(row)
        self.assertEqual(set(r[1] for r in rows), set(p.PRECISIONS))
        self.assertEqual(set(r[2] for r in rows), {'normal', 'sparse', 'small', 'wide'})
        for i, j in itertools.combinations(range(4), 2):
            self.assertEqual(len({r[i] for r in rows}), 4)
            self.assertEqual(len({r[j] for r in rows}), 4)
            self.assertEqual(len({(r[i], r[j]) for r in rows}), 16)

    def test_controls_and_rejections(self):
        jobs = runner.parse(['--suite', 'transfer']).plan
        self.assertEqual(len(jobs), 11)
        self.assertEqual(len({offline.identity(j.describe()) for j in jobs}), 11)
        for j in jobs:
            row = j.describe()
            self.assertEqual((row['tokens'], row['hidden'], row['width']), p.LARGE)
            self.assertEqual(row['seed'], 2123)
        for change in (dict(precision='tf32'), dict(width=6145), dict(seed=True), dict(profile=3)):
            with self.assertRaises(ValueError):
                offline.identity(dict(jobs[0].describe(), **change))
        for flags in (['--model', 'ffn_block'], ['--suite', 'projection', '--model', 'linear_probe'],
                      ['--suite', 'transfer', '--seed', '4']):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                runner.parse(flags)


class BlockTests(unittest.TestCase):
    def setUp(self):
        try:
            import torch
        except ImportError:
            self.skipTest('CPU torch unavailable')
        self.torch = torch
        self.matmul = SimpleNamespace(allow_hf32=True)
        self.start_patch(patch.object(torch, 'npu', SimpleNamespace(manual_seed=lambda seed: None),
                                             create=True))
        self.start_patch(patch.dict(vars(p), torch=torch, device='cpu', tn=SimpleNamespace(npu=torch.npu)))
        torch.npu.matmul = self.matmul

    def start_patch(self, patcher):
        patcher.start()
        self.addCleanup(patcher.stop)

    def block(self, name, precision, profile):
        params = dict(hidden=8, width=576 if name == 'mla_projection' else 13,
                      precision=precision, profile=profile)
        spec = resolve(name, params)
        return spec, spec.Model(5, 2123, **params)

    def test_forward_backward_and_injection(self):
        for suite in p.SUITES:
            for job in runner.parse(['--suite', suite]).plan:
                with self.subTest(**job.describe()):
                    spec, model = self.block(job.model, job.case.params['precision'], job.case.params['profile'])
                    self.assertEqual(len(digests.inputs(spec, model)), len(spec.INPUTS) + len(spec.DW))
                    ref, actual = model.run(), model.run()
                    self.assertTrue(self.matmul.allow_hf32)
                    self.assertFalse(compare.nonfinite_keys(spec.KEYS, ref))
                    self.assertFalse(compare.differences(spec, ref, actual))
                    for key in spec.KEYS:
                        item = actual[key].contiguous().clone()
                        raw = self.torch.int32 if item.element_size() == 4 else self.torch.int16
                        item.view(raw).reshape(-1)[0] ^= 1
                        changed = dict(actual, **{key: item})
                        self.assertEqual(compare.differences(spec, ref, changed), [key])
                        first = compare.mismatch_details(spec, key, ref[key], item)['first']
                        self.assertEqual(int(first['xor'], 16), 1)

    @patch.object(p, 'MLA_HIDDEN', 8)
    def test_mla_prefix_and_reciprocal_scale(self):
        def model(profile, hidden):
            params = dict(hidden=hidden, width=576, precision='fp32', profile=profile)
            return resolve('mla_projection', params).Model(5, 2136, **params)

        for profile in p.MLA_PROFILES:
            a, b, c = [model(profile, h) for h in (7, 8, 9)]
            for lhs, rhs in ((a, b), (b, c)):
                self.assertTrue(self.torch.equal(lhs.dy, rhs.dy))
                self.assertTrue(self.torch.equal(lhs.x, rhs.x[:, :-1]))
                self.assertTrue(self.torch.equal(lhs.weights[0], rhs.weights[0][:-1]))
        high, low = [model(profile, 9).run() for profile in ('inv6', 'inv-6')]
        for k in high:
            self.assertTrue(self.torch.equal(high[k], low[k] * (4096 if k == 'dWkva' else 1)), k)
        self.assertTrue(self.torch.count_nonzero(low['dWkva']))

    def test_independent_gradient_scale(self):
        models = {group: self.block('ffn_block', 'fp32', profile)[1]
                  for profile, (group, _, _) in p.FFN_SCALES.items()}
        refs = {k: m.run() for k, m in models.items()}
        for a, b, factor in [('A', 'O', 64), ('G', 'P', 1 / 64)]:
            self.assertTrue(self.torch.equal(models[a].dy * factor, models[b].dy))
            for key in p.SPECS['ffn_block'].forward:
                self.assertTrue(self.torch.equal(refs[a][key], refs[b][key]), key)
        for a, b in ['AP', 'GO']:
            for key in ['d_gate_up', 'd_norm', 'dWgate_up']:
                self.assertTrue(self.torch.equal(refs[a][key], refs[b][key]), key)
        self.assertTrue(self.torch.equal(refs['A']['down'] * 64, refs['G']['down']))
        self.assertTrue(self.torch.equal(refs['A']['dWgate_up'] * 64, refs['O']['dWgate_up']))

    def test_control_scale_and_exception_restore(self):
        for profile, sigma in [('sigma3', 3), ('sigma8', 8)]:
            _, probe = self.block('linear_probe', 'fp32', profile)
            _, ffn = self.block('ffn_block', 'fp32', profile)
            self.assertTrue(self.torch.equal(probe.down_weight, ffn.weights[0]))
            rms = ffn.run()['swiglu'].square().mean(-1).sqrt()
            self.assertTrue(self.torch.allclose(rms, self.torch.full_like(rms, sigma), rtol=.001))
            with patch.object(ffn, '_compute', side_effect=RuntimeError('test')), self.assertRaises(RuntimeError):
                ffn.run()
            self.assertTrue(self.matmul.allow_hf32)


@unittest.skipUnless(os.getenv('PROJECTION_TEST_DEVICE'), 'Set PROJECTION_TEST_DEVICE for NPU verification')
class DeviceTests(unittest.TestCase):
    def test_each_checkpoint(self):
        import torch
        for suite in p.SUITES:
            for job in runner.parse(['--suite', suite]).plan:
                case = job.case
                spec = resolve(job.model, case.params)
                spec.setup(int(os.environ['PROJECTION_TEST_DEVICE']))
                model = spec.Model(case.tokens, case.seed, **case.params)
                ref, actual = model.run(), model.run()
                self.assertFalse(compare.nonfinite_keys(spec.KEYS, ref))
                self.assertEqual(compare.differences(spec, ref, actual), [])
                for key in spec.KEYS:
                    with self.subTest(**job.describe(), checkpoint=key):
                        item = actual[key].contiguous().clone()
                        raw = torch.int32 if item.element_size() == 4 else torch.int16
                        first = item.view(raw).reshape(-1)[:1]
                        value = first.cpu()
                        value[0] ^= 1
                        first.copy_(value)
                        hits = compare.differences(spec, ref, dict(actual, **{key: item}))
                        self.assertEqual(hits, [key])
                        del item, first
                del model, ref, actual
