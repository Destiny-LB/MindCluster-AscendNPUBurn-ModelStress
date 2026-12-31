"""Test small graphs on CPU. Operator doubles exist only here, never in the NPU CLI."""
import contextlib
import io
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from sdc_lab import digests, offline, runner
from sdc_lab.compare import differences, mismatch_details, nonfinite_keys
from sdc_lab.models import MODELS, _attention, _mla, _moe
from sdc_lab.models._inputs import CoreGroup
from sdc_lab.models.training import Geometry, LanguageModel, Runtime, TrainingSpec

try:
    import torch
except ImportError:
    torch = None


TINY = Geometry(hidden=32, vocab=64, heads=4, kv_heads=2, dim=8, rotary=4,
                q_rank=12, kv_rank=8, value=4, chunk=4, keep=2)


class Operators:
    @staticmethod
    def npu_fusion_attention(q, k, v, heads, fmt, *, atten_mask, scale, keep_prob, next_tockens):
        assert fmt == 'BNSD' and next_tockens == 0 and keep_prob == 1
        factor = heads // k.size(1)
        return (torch.nn.functional.scaled_dot_product_attention(
            q, k.repeat_interleave(factor, 1), v.repeat_interleave(factor, 1),
            attn_mask=~atten_mask, scale=scale),)

    @staticmethod
    def npu_moe_token_permute(x, ids):
        order = ids.flatten().argsort(stable=True)
        return x[order // ids.size(1)], order

    @staticmethod
    def npu_moe_compute_expert_tokens(ids, n):
        return ids.bincount(minlength=n).cumsum(0)

    @staticmethod
    def npu_moe_token_unpermute(x, order, probs):
        return (x[order.argsort()].view(*probs.shape, -1) * probs.unsqueeze(-1)).sum(1)

    @staticmethod
    def apply(x, weights, groups):
        rows = []
        start = 0
        for end, w in zip(groups.tolist(), weights):
            rows.append(x[start:end] @ w)
            start = end
        return torch.cat(rows)


def tiny(name, dtype=None, tokens=20, seed=17, *, scope='full', layers=None, **inputs):
    spec = TrainingSpec(name, TINY, scope, layers)
    ops = Runtime('cpu', dtype or torch.bfloat16, Operators, Operators)
    params = dict(ffn_width=64) if name == 'dense' else dict(experts=16, expert_width=16, topk=2)
    return spec, LanguageModel(spec, ops, tokens, seed, params, **inputs)


class PlanTests(unittest.TestCase):
    def test_three_training_models(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output), self.assertRaises(SystemExit) as exit_status:
            runner.parse(['--list-models'])
        self.assertEqual(exit_status.exception.code, 0)
        self.assertEqual(output.getvalue().splitlines(), ['dense', 'mla_moe', 'hybrid_moe'])
        for name, count in [('dense', 36), ('mla_moe', 53), ('hybrid_moe', 90)]:
            spec = MODELS[name]
            self.assertEqual(len(set(spec.KEYS)), count)
            self.assertTrue({'embed', 'logits', 'loss', 'dWemb', 'dWnorm', 'dWlm'} <= set(spec.KEYS))
            self.assertEqual(spec.describe()['objective'], 'next_token')

    def test_defaults(self):
        args = runner.parse([])
        self.assertEqual((args.model, args.scope, args.case_duration), ('multi', ['full', 'core'], 60))
        self.assertEqual(len(args.plan), 24)
        self.assertEqual([j.variant for j in args.plan], ['full', 'ru', 'cs', 'ou'] * 6)
        self.assertEqual([j.model for j in args.plan[::4]], list(MODELS) * 2)
        self.assertEqual([j.seed for j in args.plan], [35017] * 12 + [35041] * 12)
        self.assertEqual({j.tokens for j in args.plan}, {2048})
        smoke = runner.parse(['--smoke'])
        self.assertIsNone(smoke.case_duration)
        self.assertEqual(len(smoke.plan), 12)
        self.assertEqual({(j.tokens, j.seed) for j in smoke.plan}, {(512, 35003)})
        self.assertEqual([j.variant for j in runner.parse(['--scope', 'core']).plan], ['ru'] * 6)
        self.assertEqual([j.variant for j in runner.parse(['--scope', 'full']).plan], ['full'] * 6)

    def test_custom_moe_plan(self):
        args = runner.parse(['--model', 'hybrid_moe', 'mla_moe', '--scope', 'full', '--experts', '32', '64',
                             '--topk', '2', '8', '--expert-width', '1024', '--seed', '0'])
        self.assertEqual([j.model for j in args.plan], ['hybrid_moe', 'mla_moe'] * 4)
        self.assertEqual([(j.params['experts'], j.params['topk']) for j in args.plan[::2]],
                         [(32, 2), (32, 8), (64, 2), (64, 8)])
        self.assertEqual({j.params['expert_width'] for j in args.plan}, {1024})

    def test_scope_plan_and_depth(self):
        args = runner.parse('--model all --scope full core --layers 4 --x-seed 0 --dy-file dy.npy'.split())
        self.assertEqual(len(args.plan), 12)
        for full, core in zip(args.plan[::2], args.plan[1::2]):
            self.assertEqual((full.model, full.params, full.seed), (core.model, core.params, core.seed))
            self.assertEqual(full.core_seeds, {})
            self.assertEqual(core.core_seeds, dict(x_seed=0, dy_seed=None))
            self.assertEqual(len(core.spec.blocks), 4)
            self.assertEqual(full.spec.scope, 'full')
            self.assertEqual(core.spec.scope, 'core')
            self.assertEqual(core.variant, 'custom')
            self.assertEqual(len(set(core.spec.KEYS)), len(core.spec.KEYS))
        self.assertEqual(args.training['hybrid_moe']['core']['attention'], ['linear', 'sparse'] * 2)
        self.assertEqual([len(m.configured('core').KEYS) for m in MODELS.values()], [27, 44, 81])

    def test_invalid_arguments(self):
        for flags in ('--scope core core', '--scope block', '--layers 0', '--model all --layers 3',
                      '--scope core --x-seed -1', '--scope core --dy-seed 9223372036854775808',
                      '--scope core --x-file x.npy --x-seed 0', '--scope full --dy-seed 5',
                      '--scope full --x-file x.npy', '--scope core full', '--smoke --case-duration 20',
                      '--check-env --case-duration 20',
                      '--scope core --dy-file dy.npy --seq-length 512 1024',
                      '--model all dense', '--model dense dense', '--model unknown',
                      '--model hybrid_moe --ffn-width 6144', '--model dense --topk 4',
                      '--model hybrid_moe --seq-length 127', '--model mla_moe --experts 8',
                      '--model all --expert-width 512', '--model mla_moe --topk 0',
                      '--model dense --ffn-width 0', '--duration 60', '--case-duration 0', '--case-duration -1',
                      '--seed -1', '--seed 9223372036854775808', '--device -1'):
            with self.subTest(flags=flags), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                runner.parse(flags.split())

    def test_no_implicit_backend(self):
        with self.assertRaisesRegex(RuntimeError, 'NPU setup'):
            TrainingSpec('dense', TINY).build(20, 42, ffn_width=64)

    def test_missing_case_is_not_full_coverage(self):
        args = runner.parse(['--case-duration', '1', '--no-digest'])
        report = MagicMock(args=args, info=dict(cases=0, skipped_cases=0, total_errors=0), digests=None)

        def measure(spec, job, output, **kwargs):
            if output.context['case'] != 2:
                output.info['cases'] += 1

        with patch.object(runner, 'run_case', side_effect=measure):
            self.assertEqual(runner.run_plan(report), 'PARTIAL')
        report.event.assert_called_once_with('PARTIAL_PLAN', remaining=1)


@unittest.skipIf(torch is None, 'Requires CPU torch')
class TrainingTests(unittest.TestCase):
    def test_core_from_full_boundary_reproduces_every_shared_checkpoint(self):
        for name in MODELS:
            for layers in (None, 4):
                with self.subTest(model=name, layers=layers):
                    full, a = tiny(name, layers=layers)
                    ref = a.run()
                    core, b = tiny(name, scope='core', layers=layers, x=ref['embed'], dy=ref['dout'])
                    self.assertEqual(set(full.KEYS) - set(core.KEYS),
                                     {'embed', 'final', 'logits', 'loss', 'dout', 'dlogits',
                                      'dWemb', 'dWlm', 'dWnorm'})
                    self.assertFalse(any(hasattr(b, k) for k in ('emb', 'lm', 'norm', 'token_ids', 'labels')))
                    self.assertEqual(len(b.weights), len(a.weights) - 3)
                    for w, v in zip(b.weights, a.weights):
                        self.assertTrue(torch.equal(w, v))
                    self.assertEqual(len(core.INPUTS), len(set(core.INPUTS)))
                    self.assertEqual(set(digests.inputs(core, b)), set(core.INPUTS) |
                                     {'weight.' + k[1:] for k in core.DW})
                    gold = {k: ref[k] for k in core.KEYS}
                    for _ in range(2):
                        got = b.run()
                        self.assertEqual(differences(core, gold, got), [])
                        self.assertTrue(all(not t.requires_grad for t in got.values()))
                    self.assertTrue(all(w.grad is None for w in (*b.weights, b.x)))

    def test_core_variants_share_weights_and_match_full_scales(self):
        state = torch.random.get_rng_state()
        for name in MODELS:
            with self.subTest(model=name):
                _, model = tiny(name)
                group = CoreGroup()
                group.observe(model.run())
                _, *jobs = runner.parse(['--model', name, '--smoke']).plan
                spec = TrainingSpec(name, TINY, 'core')
                spec.runtime = model.runtime
                cases = [replace(j, spec=spec, tokens=20, params=model.params) for j in jobs]
                ru, cs, ou = [group.build(j) for j in cases]
                self.assertIs(ru.dy, ou.dy)
                self.assertIsNot(ru.x, ou.x)
                self.assertIsNot(ru.dy, cs.dy)
                self.assertFalse(torch.equal(cs.x, ou.x))
                self.assertTrue(torch.equal(cs.x, group.build(cases[1]).x))
                for tensor, key in [(cs.x, 'x'), (cs.dy, 'dy'), (ou.x, 'x')]:
                    actual = tensor.float().square().mean().sqrt().item()
                    self.assertAlmostEqual(actual / group.scales[key], 1., delta=.005)
                for view in (ru, cs, ou):
                    self.assertIs(view.weights, ru.weights)
                    self.assertEqual(differences(spec, view.run(), view.run()), [])
                    self.assertTrue(all(w.grad is None for w in (*view.weights, view.x)))
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))

    def test_default_formal_plan_with_simulated_clock(self):
        # Virtual time includes warmup and reference passes. Use real CPU graphs at tiny scale.
        clock = [0.]
        original = LanguageModel.run

        def run(current):
            clock[0] += 10.
            return original(current)

        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            for name, spec in MODELS.items():
                _, model = tiny(name)
                params = {k: (v, (v,)) for k, v in model.params.items()}
                stack.enter_context(patch.multiple(spec, runtime=model.runtime, shape=TINY, PARAMETERS=params,
                                                  LENGTHS=(20,), DEFAULT_LENGTH=20,
                                                  setup=lambda _: dict(missing_ops=[])))
            stack.enter_context(patch('time.monotonic', side_effect=lambda: clock[0]))
            stack.enter_context(patch.object(LanguageModel, 'run', run))
            stack.enter_context(patch.object(sys, 'argv', ['main.py', '--no-digest', '--output', tmp]))
            self.assertEqual(runner.main(), 0)
            path, = Path(tmp).iterdir()
            s = offline.read(path / 'summary.json')
            self.assertEqual((s['cases'], s['planned_cases'], s['measured_s']), (24, 24, 1440.))
            self.assertEqual(s['wall_s'], 24 * (30. + 60.))
            events = [json.loads(r) for r in (path / 'events.jsonl').read_text().splitlines()]
            self.assertEqual([e['elapsed_s'] for e in events if e['kind'] == 'CASE_DONE'], [60.] * 24)
            self.assertEqual([v['cases'] for v in s['by_variant'].values()], [6] * 4)

    def test_failed_full_cannot_reuse_previous_seed_scales(self):
        _, model = tiny('dense')
        original = LanguageModel.run

        def run(current):
            result = original(current)
            if current.spec.scope == 'full' and torch.equal(current.token_ids, second_ids):
                result['loss'].fill_(float('nan'))
            return result

        second_ids = tiny('dense', seed=23)[1].token_ids
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            stack.enter_context(patch.multiple(MODELS['dense'], runtime=model.runtime, shape=TINY,
                                              PARAMETERS={'ffn_width': (64, (64,))},
                                              LENGTHS=(20,), SMOKE_LENGTH=20,
                                              setup=lambda _: dict(missing_ops=[])))
            stack.enter_context(patch.object(LanguageModel, 'run', run))
            stack.enter_context(patch.object(sys, 'argv', ['main.py', '--model', 'dense', '--seed', '17', '23',
                                                           '--smoke', '--no-digest', '--output', tmp]))
            self.assertEqual(runner.main(), 3)
            path, = Path(tmp).iterdir()
            summary = offline.read(path / 'summary.json')
            self.assertEqual((summary['cases'], summary['skipped_cases']), (5, 3))
            events = [json.loads(r) for r in (path / 'events.jsonl').read_text().splitlines()]
            self.assertEqual([(r['seed'], r['variant'], r['reason']) for r in events if r['kind']=='CASE_SKIPPED'],
                             [(23, 'full', 'UNSTABLE_REFERENCE'), (23, 'cs', 'MISSING_FULL_SCALES'),
                              (23, 'ou', 'MISSING_FULL_SCALES')])

    def test_core_independent_inputs_impact_only_expected_paths(self):
        for name in MODELS:
            with self.subTest(model=name):
                spec, a = tiny(name, scope='core')
                ref = a.run()
                _, b = tiny(name, scope='core', dy_seed=71)
                self.assertTrue(torch.equal(a.x, b.x))
                self.assertFalse(torch.equal(a.dy, b.dy))
                hits = differences(spec, ref, b.run())
                self.assertIn('dx', hits)
                self.assertTrue(set(hits).isdisjoint(spec.FWD))
                _, c = tiny(name, scope='core', x_seed=71)
                self.assertTrue(torch.equal(a.dy, c.dy))
                self.assertFalse(torch.equal(a.x, c.x))
                self.assertTrue(set(differences(spec, ref, c.run())).intersection(spec.FWD))
                dy = torch.zeros_like(a.dy)
                _, d = tiny(name, scope='core', dy=dy)
                dy.fill_(1)
                result = d.run()
                self.assertTrue(all(result[k].count_nonzero() == 0 for k in spec.BWD + spec.DW))

    def test_core_rejects_invalid_tensors(self):
        for t in (torch.ones(20, 1), torch.ones(20, 32, dtype=torch.int32),
                  torch.full((20, 32), float('nan')), torch.full((20, 32), torch.finfo(torch.float32).max)):
            with self.assertRaises(ValueError):
                tiny('dense', scope='core', x=t)
        with self.assertRaises(ValueError):
            tiny('dense', dy=torch.ones(20, 32))
        with self.assertRaises(ValueError):
            tiny('dense', scope='core', dy=torch.ones(20, 32), dy_seed=1)

    def test_core_error_is_reported_separately(self):
        # Flip one BF16 mantissa bit in a single core step, after clean reference runs.
        original = LanguageModel.run
        calls = 0

        def run(model):
            nonlocal calls
            result = original(model)
            if model.spec.scope == 'core':
                calls += 1
                if calls == 4:
                    result['dWdown'].view(torch.int16)[0, 0] ^= 1
            return result

        _, model = tiny('dense')
        spec = MODELS['dense']
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            stack.enter_context(patch.multiple(spec, runtime=model.runtime, shape=TINY,
                                              PARAMETERS={'ffn_width': (64, (64,))},
                                              LENGTHS=(20,), SMOKE_LENGTH=20,
                                              setup=lambda _: dict(missing_ops=[])))
            stack.enter_context(patch.object(LanguageModel, 'run', run))
            stack.enter_context(patch.object(sys, 'argv', ['main.py', '--model', 'dense',
                                                           '--smoke', '--no-digest', '--output', tmp]))
            self.assertEqual(runner.main(), 2)
            path, = Path(tmp).iterdir()
            summary = offline.read(path / 'summary.json')
            self.assertEqual(summary['status'], 'MISMATCH')
            self.assertEqual(summary['by_scope']['full']['errors'], 0)
            self.assertEqual(summary['by_scope']['core']['errors'], 1)
            self.assertEqual(summary['by_variant']['ru']['errors'], 1)
            self.assertEqual(summary['by_model']['dense']['errors'], 1)
            events = [json.loads(r) for r in (path / 'events.jsonl').read_text().splitlines()]
            hit, = [r for r in events if r['kind'] == 'MISMATCH']
            self.assertEqual((hit['scope'], hit['keys'], hit['case_step']), ('core', ['dWdown'], 1))

    def test_production_shapes_without_allocating_weights(self):
        # Meta tensors check real geometry. Only the group boundaries are
        # data-dependent, so use one expert as a stand-in for the GMM shape.
        class Shapes(Operators):
            @staticmethod
            def npu_moe_compute_expert_tokens(ids, n):
                return ids.new_empty(n)

            @staticmethod
            def apply(x, weights, groups):
                if weights.size(0) != groups.numel():
                    raise ValueError('Expert and group counts differ')
                return x @ weights[0]

        rt = Runtime('meta', torch.bfloat16, Shapes, Shapes)
        with torch.device('meta'):
            for name, spec in MODELS.items():
                for length in spec.LENGTHS:
                    with self.subTest(model=name, length=length):
                        params = {k: max(allowed) if length == 4096 else default
                                  for k, (default, allowed) in spec.PARAMETERS.items()}
                        model = LanguageModel(spec, rt, length, 42, params)
                        result = model.run()
                        self.assertEqual(result['logits'].shape, (length, spec.shape.vocab))
                        self.assertEqual(result['dx'].shape, (length, spec.shape.hidden))
                        self.assertEqual(len(spec.DW), len(model.weights))
                        for key, w in zip(spec.DW, model.weights):
                            self.assertEqual(result[key].shape, w.shape, key)
                        for key, v in result.items():
                            dtype = torch.float32 if key in spec.FP32 else torch.bfloat16
                            self.assertEqual(v.dtype, dtype, key)
                        core = spec.configured('core')
                        direct = LanguageModel(core, rt, length, 42, params).run()
                        for key in core.KEYS:
                            self.assertEqual((direct[key].shape, direct[key].dtype),
                                             (result[key].shape, result[key].dtype), key)

    def test_input_file_validation(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest('File input requires NumPy')
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'input.npy'
            args = runner.parse(['--scope', 'core', '--smoke', '--dy-file', str(p)])
            for data in (np.empty((1, 2048)), np.zeros((512, 2048), dtype='int8'),
                         np.full((512, 2048), np.inf), np.array([object()])):
                np.save(p, data)
                with self.assertRaises(ValueError):
                    runner.load_inputs(args)

    def test_cli_digest_roundtrip(self):
        try:
            import numpy
        except ImportError:
            self.skipTest('Digest round trip requires NumPy')
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            stack.enter_context(patch.object(torch, 'npu', MagicMock(), create=True))
            stack.enter_context(patch.object(digests, 'runtime_versions', return_value=dict(cann='test', driver='test')))
            env = dict(missing_ops=[], torch='cpu', torch_npu='mock', device_name='CPU-test')
            for name, spec in MODELS.items():
                _, model = tiny(name)
                params = {k: (v, (v,)) for k, v in model.params.items()}
                stack.enter_context(patch.multiple(spec, runtime=model.runtime, shape=TINY, PARAMETERS=params,
                                                  LENGTHS=(20,), SMOKE_LENGTH=20, setup=lambda _: env))
            paths = []
            for label in ('a', 'b', 'different', 'full', 'default1', 'default2'):
                out = Path(tmp) / label
                argv = ['main.py', '--model', 'all', '--smoke', '--output', str(out)]
                if label == 'full':
                    argv += ['--scope', 'full']
                elif not label.startswith('default'):
                    x = Path(tmp) / (label + '-x.npy')
                    dy = Path(tmp) / (label + '-dy.npy')
                    numpy.save(x, numpy.arange(20 * 32, dtype='float32').reshape(20, 32) / 1000)
                    numpy.save(dy, numpy.full((20, 32), 2. if label == 'different' else 1.))
                    argv += ['--scope', 'full', 'core', '--x-file', str(x), '--dy-file', str(dy)]
                with patch.object(sys, 'argv', argv):
                    self.assertEqual(runner.main(), 0)
                path, = out.iterdir()
                paths.append(path)
                summary = offline.read(path / 'summary.json')
                if label.startswith('default'):
                    self.assertEqual((summary['steps'], summary['digests']['cases']), (36, 12))
                    self.assertEqual({k: v['cases'] for k, v in summary['by_variant'].items()},
                                     {'full': 3, 'ru': 3, 'cs': 3, 'ou': 3})
                    continue
                if label == 'full':
                    self.assertEqual((summary['steps'], summary['digests']['cases']), (9, 3))
                    continue
                self.assertEqual((summary['steps'], summary['digests']['cases']), (18, 6))
                for scope in ('full', 'core'):
                    stats = summary['by_scope'][scope]
                    self.assertEqual((stats['cases'], stats['steps'], stats['total_errors']), (3, 9, 0))
                self.assertAlmostEqual(sum(s['measured_s'] for s in summary['by_scope'].values()),
                                       summary['measured_s'])
                rows = [json.loads(v) for v in (path / 'events.jsonl').read_text().splitlines()]
                ready = [r for r in rows if r['kind'] == 'READY']
                self.assertEqual([r['blocks'] for r in ready], [1, 1, 1, 1, 2, 2])
                self.assertTrue(all(('loss' in r) == (r['scope'] == 'full') for r in ready))
                self.assertEqual(len([r for r in rows if r.get('blocks_per_s', 0) > 0]), 6)
            ref, target, different, full, first, second = paths
            comparison = offline.evaluate(first, [second])['targets'][0]
            self.assertEqual(comparison['counts'], {'PASS': 12})
            plan = offline.read(second / 'plan.json')
            plan[2]['variant'] = 'ru'
            (second / 'plan.json').write_text(json.dumps(plan))
            with self.assertRaisesRegex(ValueError, 'Incomplete paired plan'):
                offline.Snapshot(second)
            self.assertEqual(offline.evaluate(ref, [target])['status'], 'PASS')
            self.assertEqual(offline.evaluate(ref, [full])['status'], 'INCOMPATIBLE')
            comparison = offline.evaluate(ref, [different])['targets'][0]
            self.assertEqual(comparison['counts'], {'PASS': 3, 'INPUT_MISMATCH': 3})
            self.assertEqual([c['keys'] for c in comparison['cases'] if c['scope'] == 'core'], [['dy']] * 3)
            f = target / 'digests.jsonl'
            rows = [json.loads(v) for v in f.read_text().splitlines()]
            rows[1]['inputs']['dy']['shape'] = [20, 31]
            f.write_text(''.join(json.dumps(r) + '\n' for r in rows))
            self.assertEqual(offline.evaluate(ref, [target])['status'], 'INCONCLUSIVE')
            rows[1]['inputs']['dy']['shape'] = [20, 32]
            rows[0]['outputs']['loss']['sha256'] = '0' * 64
            f.write_text(''.join(json.dumps(r) + '\n' for r in rows))
            self.assertEqual(offline.evaluate(ref, [target])['status'], 'MISMATCH')
            rows[0]['outputs']['loss']['shape'] = [1]
            f.write_text(''.join(json.dumps(r) + '\n' for r in rows))
            self.assertEqual(offline.evaluate(ref, [target])['status'], 'INCONCLUSIVE')

    def test_full_backward_and_repeatability(self):
        for name in MODELS:
            with self.subTest(name=name):
                spec, model = tiny(name)
                before = [v.detach().clone() for v in model.weights]
                a, b = model.run(), model.run()
                self.assertEqual(len(spec.KEYS), len(set(spec.KEYS)))
                self.assertEqual(set(spec.KEYS), set(a))
                self.assertEqual(nonfinite_keys(spec.KEYS, a), [])
                self.assertEqual(differences(spec, a, b), [])
                self.assertTrue(all(not t.requires_grad for t in a.values()))
                self.assertEqual(len(model.weights), len(spec.DW))
                for k, w, original in zip(spec.DW, model.weights, before):
                    self.assertTrue(torch.equal(w, original) and w.grad is None)
                    self.assertEqual(a[k].shape, w.shape)
                    self.assertGreater(a[k].abs().max().item(), 0., k)
                self.assertEqual(set(digests.inputs(spec, model)), set(spec.INPUTS) | {'weight.'+s[1:] for s in spec.DW})
                self.assertEqual(a['loss'].ndim, 0)
                self.assertTrue(torch.equal(model.token_ids[1:], model.labels[:-1]))
                self.assertTrue(torch.equal(a['loss'], torch.nn.functional.cross_entropy(
                    a['logits'].float(), model.labels)))
                self.assertTrue(torch.equal(a['embed'], model.emb[model.token_ids]))
                changed = dict(b, loss=b['loss'] + 1)
                self.assertEqual(differences(spec, a, changed), ['loss'])
                detail = mismatch_details(spec, 'loss', a['loss'], changed['loss'])
                self.assertEqual(detail['first']['index'], [])
                self.assertEqual(detail['first']['expected'], str(a['loss'].item()))

    def test_embedding_accumulates_repeated_ids(self):
        for name in MODELS:
            with self.subTest(name=name):
                spec, model = tiny(name, torch.float32)
                a = model.run()
                ref = torch.zeros_like(model.emb).index_add_(0, model.token_ids, a['dx'])
                torch.testing.assert_close(a['dWemb'], ref)
                self.assertEqual(model.token_ids[0], model.token_ids[2])
                d = a['logits'].softmax(-1)
                d[torch.arange(len(d)), model.labels] -= 1
                torch.testing.assert_close(a['dlogits'], d / len(d))
                torch.testing.assert_close(a['dWlm'], a['dlogits'].T @ a['final'])

    def test_causal_and_reproducible(self):
        for name in MODELS:
            with self.subTest(name=name):
                _, a = tiny(name)
                spec, b = tiny(name)
                ref = a.run()
                self.assertEqual(differences(spec, ref, b.run()), [])
                b.token_ids[13:] = (b.token_ids[13:] + 1) % TINY.vocab
                got = b.run()
                self.assertTrue(torch.equal(ref['logits'][:13], got['logits'][:13]))
                self.assertFalse(torch.equal(ref['logits'][13:], got['logits'][13:]))

    def test_group_selection_and_unbiased_gradients(self):
        # The largest score loses on top-two sum. Bias qualifies group 3,
        # but has no effect on the mixture weights after selection.
        scores = torch.full((1, 64), .01)
        selected = [0, 1, 8, 9, 16, 17, 24, 25]
        scores[0, selected + [32]] = torch.tensor([.90, .89, .80, .79, .70, .69, .40, .39, .99])
        logits = scores.logit().requires_grad_()
        bias = torch.zeros(64)
        bias[24:26] = .20
        prob, ids = _moe.route(logits, bias, 8)
        self.assertEqual(ids.tolist(), [selected])
        expected = scores[:, selected]
        torch.testing.assert_close(prob, 2.5 * expected / expected.sum())
        (prob * torch.arange(8)).sum().backward()
        self.assertEqual(logits.grad[0].nonzero().flatten().tolist(), selected)

    def test_routing_across_expert_counts(self):
        for experts in (32, 64):
            logits = torch.linspace(-2., 2., experts).expand(3, -1)
            for k in (2, 4, 8):
                weights, ids = _moe.route(logits, torch.zeros(experts), k)
                self.assertEqual(ids.shape, (3, k))
                self.assertEqual(ids[0].tolist(), list(range(experts-1, experts-k-1, -1)))
                torch.testing.assert_close(weights.sum(-1), torch.full((3,), _moe.ROUTE_SCALE))

    def test_mla_rotary_pairs(self):
        x = torch.arange(MODELS['mla_moe'].shape.rotary).float().view(1, 1, 1, -1)
        y = _mla.rotate_pairs(x, torch.tensor(0.), torch.tensor(1.))
        torch.testing.assert_close(y[..., ::2], -x[..., 1::2])
        torch.testing.assert_close(y[..., 1::2], x[..., ::2])

    def test_linear_against_explicit_causal_attention_and_gradient(self):
        gen = torch.Generator().manual_seed(91)
        q, k, v = (torch.randn(5, 2, 4, 8, generator=gen, requires_grad=True) for _ in range(3))
        mask = torch.ones(4, 4, dtype=torch.bool).triu(1)
        actual = _attention.linear(q, k, v, mask, lambda name, t: t)
        def flat(x):
            return x.transpose(0, 1).reshape(2, 20, 8)
        a, b = (torch.nn.functional.elu(flat(x)) + 1 for x in (q, k))
        weights = (a @ b.transpose(-1, -2)).tril()
        expected = (weights / weights.sum(-1, keepdim=True)) @ flat(v)
        torch.testing.assert_close(flat(actual), expected)
        for x, y in zip(torch.autograd.grad(actual.sum(), (q, k, v)),
                        torch.autograd.grad(expected.sum(), (q, k, v))):
            torch.testing.assert_close(x, y, atol=2e-5, rtol=2e-5)

    def test_sparse_gathers_only_selected_causal_blocks(self):
        q = torch.ones(5, 1, 4, 2)
        k = torch.arange(5.).view(5, 1, 1, 1).expand_as(q)
        v = torch.randn_like(q).requires_grad_()
        seen = {}
        mask = torch.ones(4, 4, dtype=torch.bool).triu(1)
        a = _attention.sparse(q, k, v, mask, seen.setdefault, 2)
        self.assertEqual(seen['selected'].tolist(), [[-1, -1], [0, -1], [1, 0], [2, 1], [3, 2]])
        self.assertTrue(torch.equal(a[0, 0, 0], v[0, 0, 0]))
        gradient, = torch.autograd.grad(a[4, 0, 0].sum(), (v,))
        self.assertTrue(torch.equal(gradient[:2], torch.zeros_like(gradient[:2])))
        self.assertGreater(gradient[2:4].min(), 0)
        self.assertEqual(gradient[4, :, 1:].count_nonzero(), 0)
        q[4] *= -1
        seen = {}
        _attention.sparse(q, k, v, mask, seen.setdefault, 2)
        self.assertEqual(seen['selected'][4].tolist(), [0, 1])
        with self.assertRaises(ValueError):
            tiny('hybrid_moe', tokens=12)

    @unittest.skipUnless(os.getenv('TRAINING_TEST_DEVICE'), 'Set TRAINING_TEST_DEVICE for NPU verification')
    def test_native_training(self):
        for spec in (m.configured(s) for m in MODELS.values() for s in ('full', 'core')):
            self.assertEqual(spec.setup(int(os.environ['TRAINING_TEST_DEVICE']))['missing_ops'], [])
            params = {k: v[0] for k, v in spec.PARAMETERS.items()}
            model = spec.build(spec.SMOKE_LENGTH, spec.SMOKE_SEED, **params)
            ref = model.run()
            self.assertEqual(nonfinite_keys(spec.KEYS, ref), [])
            self.assertEqual(differences(spec, ref, model.run()), [])
            del ref, model
