"""Test small graphs on CPU. Operator doubles exist only here, never in the NPU CLI."""
import contextlib
import io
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


def tiny(name, dtype=None, tokens=20, seed=17):
    spec = TrainingSpec(name, TINY)
    ops = Runtime('cpu', dtype or torch.bfloat16, Operators, Operators)
    params = dict(ffn_width=64) if name == 'dense' else dict(experts=16, expert_width=16, topk=2)
    return spec, LanguageModel(spec, ops, tokens, seed, params)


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
        self.assertEqual((args.model, args.case_duration, args.duration), ('dense', 60, None))
        self.assertEqual([(j.tokens, j.seed) for j in args.plan], [(2048, 35017), (2048, 35041)])
        full = runner.parse(['--model', 'all'])
        self.assertEqual([j.model for j in full.plan], list(MODELS) * 2)
        self.assertEqual([j.seed for j in full.plan], [35017] * 3 + [35041] * 3)
        smoke = runner.parse(['--model', 'all', '--smoke'])
        self.assertEqual([j.model for j in smoke.plan], list(MODELS))
        self.assertEqual({(j.tokens, j.seed) for j in smoke.plan}, {(512, 35003)})

    def test_custom_moe_plan(self):
        args = runner.parse(['--model', 'hybrid_moe', 'mla_moe', '--experts', '32', '64',
                             '--topk', '2', '8', '--expert-width', '1024', '--seed', '0'])
        self.assertEqual([j.model for j in args.plan], ['hybrid_moe', 'mla_moe'] * 4)
        self.assertEqual([(j.params['experts'], j.params['topk']) for j in args.plan[::2]],
                         [(32, 2), (32, 8), (64, 2), (64, 8)])
        self.assertEqual({j.params['expert_width'] for j in args.plan}, {1024})

    def test_invalid_arguments(self):
        for flags in ('--model all dense', '--model dense dense', '--model unknown',
                      '--model hybrid_moe --ffn-width 6144', '--model dense --topk 4',
                      '--model hybrid_moe --seq-length 127', '--model mla_moe --experts 8',
                      '--model all --expert-width 512', '--model mla_moe --topk 0',
                      '--model dense --ffn-width 0', '--case-duration 0', '--duration -1',
                      '--seed -1', '--seed 9223372036854775808', '--device -1'):
            with self.subTest(flags=flags), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                runner.parse(flags.split())

    def test_no_implicit_backend(self):
        with self.assertRaisesRegex(RuntimeError, 'NPU setup'):
            TrainingSpec('dense', TINY).build(20, 42, ffn_width=64)

    def test_short_budget_is_not_full_coverage(self):
        args = runner.parse(['--model', 'all', '--duration', '1', '--no-digest'])
        report = MagicMock(args=args, info=dict(measured_s=0, cases=0, skipped_cases=0, total_errors=0),
                           digests=None)
        def measure(*args, **kwargs):
            report.info.update(measured_s=1, cases=1)
        with patch.object(runner, 'run_case', side_effect=measure):
            self.assertEqual(runner.run_plan(report), 'PARTIAL')
        report.event.assert_called_once_with('PARTIAL_PLAN', remaining=5)


@unittest.skipIf(torch is None, 'Requires CPU torch')
class TrainingTests(unittest.TestCase):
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
            for label in ('a', 'b'):
                out = Path(tmp) / label
                argv = ['main.py', '--model', 'all', '--smoke', '--output', str(out)]
                with patch.object(sys, 'argv', argv):
                    self.assertEqual(runner.main(), 0)
                path, = out.iterdir()
                summary = offline.read(path / 'summary.json')
                self.assertEqual((summary['steps'], summary['digests']['cases']), (9, 3))
                self.assertEqual(summary['checkpoints'], {name: spec.KEYS for name, spec in MODELS.items()})
                rows = [json.loads(v) for v in (path / 'events.jsonl').read_text().splitlines()]
                self.assertEqual([r['blocks'] for r in rows if r['kind'] == 'READY'], [1, 1, 2])
                self.assertEqual(len([r for r in rows if r.get('blocks_per_s', 0) > 0]), 3)
                paths.append(path)
            ref, target = paths
            self.assertEqual(offline.evaluate(ref, [target])['status'], 'PASS')
            f = target / 'digests.jsonl'
            rows = [json.loads(v) for v in f.read_text().splitlines()]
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
        for spec in MODELS.values():
            self.assertEqual(spec.setup(int(os.environ['TRAINING_TEST_DEVICE']))['missing_ops'], [])
            params = {k: v[0] for k, v in spec.PARAMETERS.items()}
            model = spec.build(spec.SMOKE_LENGTH, spec.SMOKE_SEED, **params)
            ref = model.run()
            self.assertEqual(nonfinite_keys(spec.KEYS, ref), [])
            self.assertEqual(differences(spec, ref, model.run()), [])
            del ref, model
