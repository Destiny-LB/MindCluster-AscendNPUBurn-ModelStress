"""Offline library invariants and opt-in NPU functional tests."""
from collections import Counter
import contextlib
import io
import itertools
import json
import os
from functools import partial
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from sdc_lab import cases, execution, offline, runner
from sdc_lab.models import MODELS
from sdc_lab.report import counters

DENSE = 'simplified_dense'
QWEN = 'simplified_qwen'
DS = 'simplified_ds'


def suite(model, name):
    return cases.load_suite(model, MODELS[model], name)


def block_cases(rows):
    return [c for c in rows if 'path' not in c.params]


def identity(case):
    return tuple(sorted(case.describe().items()))


class LibraryTests(unittest.TestCase):
    def test_branch_checkpoints(self):
        for name, spec in MODELS.items():
            with self.subTest(model=name):
                self.assertTrue({'d_norm1_input_fp32', 'd_norm2_input_fp32'} <= set(spec.FP32))
                self.assertTrue(set(spec.FP32) <= set(spec.KEYS))
                self.assertTrue({'d_norm2_input_fp32', 'd_norm2_input', 'd_silu'} <= set(spec.BWD))
                self.assertNotIn('d_silu', spec.FP32)
                self.assertEqual('d_shared_silu' in spec.BWD, name == DS)
                self.assertEqual(len(spec.KEYS), len(set(spec.KEYS)))

    def test_saved_suites(self):
        self.assertEqual(cases.SUITES, ('baseline', 'rotation'))
        for model in MODELS:
            with self.subTest(model=model):
                files = (cases.LIBRARY / model).glob('*.json')
                self.assertCountEqual([p.stem for p in files], cases.SUITES)
                baseline, = suite(model, 'baseline')
                self.assertEqual(len(baseline), 18)
                replaced = {DENSE: (128, 512, 2048), DS: (128, 512), QWEN: (128, 4096)}[model]
                defaults = [c for c in cases.expand(MODELS[model])
                            if c.seed != 2124 or c.tokens not in replaced]
                self.assertCountEqual([c for c in baseline[:8] if 'path' not in c.params], defaults)
                self.assertTrue(all('path' not in c.params for c in baseline[8:]))

    def test_historical_cases_run_early_in_every_round(self):
        qwen = dict(experts=128, topk=8, expert_width=768)
        ds = dict(experts=256, topk=8, expert_width=512, q_rank=1536, kv_rank=512, shared_width=512)
        expected = {
            1: (DENSE, 128, 2123, dict(ffn_width=6144, attention='mha', norm='rmsnorm')),
            2: (QWEN, 512, 2123, qwen),
            3: (DS, 2048, 2124, ds),
            5: (QWEN, 512, 2124, qwen),
            6: (DS, 4096, 2123, ds),
            8: (QWEN, 2048, 2124, qwen),
        }
        for name in cases.SUITES:
            plan = runner.parse(['--model', 'all', '--suite', name]).plan
            for number, jobs in itertools.groupby(plan, key=lambda j: j.round):
                with self.subTest(suite=name, round=number):
                    actual = {i: (j.model, j.case.tokens, j.case.seed, j.case.params)
                              for i, j in enumerate(jobs, 1) if i in expected}
                    self.assertEqual(actual, expected)

    def test_unregistered_suite_is_rejected(self):
        name = 'unregistered'
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / DENSE / f'{name}.json'
            path.parent.mkdir()
            row = dict(tokens=128, seed=2123, ffn_width=6144, attention='mha', norm='rmsnorm')
            path.write_text(json.dumps(dict(model=DENSE, suite=name, rounds=[[row]])))
            with self.assertRaisesRegex(ValueError, 'Unknown suite'):
                cases.load_suite(DENSE, MODELS[DENSE], name, tmp)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            runner.parse(['--suite', name])

    def test_rotation_membership(self):
        for model, unique, paths in (
            (DENSE, 37, [('ffn',)] * 3),
            (QWEN, 59, [('gmm_dw',), ('gmm_dx',), ('gmm_dx', 'gmm_dw')]),
            (DS, 61, [('mla',), ('mla',), ('mla', 'mla')]),
        ):
            with self.subTest(model=model):
                rounds = suite(model, 'rotation')
                counts = Counter(identity(c) for rows in rounds for c in block_cases(rows))
                self.assertEqual(len(counts), unique)
                self.assertTrue(set(counts.values()) <= {1, 3})
                windows = []
                for rows, expected in zip(rounds, paths, strict=True):
                    continuous = [c for c in rows if 'path' in c.params]
                    self.assertEqual([c.params['path'] for c in continuous], list(expected))
                    windows.extend(continuous)
                self.assertEqual(len(set(map(identity, windows))), len(windows))
                baseline, = suite(model, 'baseline')
                for case in baseline:
                    if 'path' in case.params:
                        self.assertIn(case, windows)

    def test_dense_structures(self):
        shared = [
            (512, 6143, 'explicit', 'rmsnorm'),
            (2048, 6145, 'explicit', 'rmsnorm'),
            (128, 6146, 'mqa', 'layernorm'),
            (2048, 6142, 'mha', 'layernorm'),
        ]
        extra = {
            'baseline': [(127, 6145, 'mqa', 'rmsnorm')],
            'rotation': [
                (512, 6142, 'mqa', 'layernorm'),
                (2048, 6146, 'mqa', 'rmsnorm'),
                (513, 6144, 'explicit', 'rmsnorm'),
                (513, 6145, 'mha', 'layernorm'),
                (512, 6144, 'explicit', 'layernorm'),
                (513, 6144, 'mqa', 'rmsnorm'),
            ],
        }
        for name in cases.SUITES:
            variants = []
            for c in itertools.chain(*suite(DENSE, name)):
                if 'path' in c.params:
                    continue
                a, n = c.params['attention'], c.params['norm']
                if (a, n) != ('mha', 'rmsnorm'):
                    self.assertEqual(c.seed, 2123)
                    variants.append((c.tokens, c.params['ffn_width'], a, n))
            self.assertCountEqual(variants, shared + extra[name])

    def test_dense_manual_replay(self):
        plan = runner.parse(['--model', DENSE, '--seq-length', '512', '--seed', '2123',
                             '--ffn-width', '6142', '--attention', 'mha', 'mqa', 'explicit',
                             '--norm', 'rmsnorm', 'layernorm']).plan
        self.assertEqual(len(plan), 6)
        self.assertEqual(len({offline.identity(j.describe()) for j in plan}), 6)
        rotation = list(itertools.chain(*suite(DENSE, 'rotation')))
        replay = next(j.case for j in plan if j.case.params['attention'] == 'mqa'
                      and j.case.params['norm'] == 'layernorm')
        self.assertIn(replay, rotation)
        with self.assertRaises(ValueError):
            offline.identity(dict(plan[0].describe(), norm='unknown'))

    def test_dense_baseline_boundaries(self):
        rows, = suite(DENSE, 'baseline')
        blocks = [c for c in rows if 'path' not in c.params]
        self.assertEqual({c.tokens for c in blocks}, {127, 128, 129, 511, 512, 513, 2047, 2048, 2049, 4096})
        self.assertEqual({c.params['ffn_width'] for c in blocks}, set(range(6142, 6147)))
        design = []
        for c in blocks:
            if c.tokens != 4096:
                base = min((128, 512, 2048), key=lambda n: abs(n - c.tokens))
                design.append((base, c.tokens - base, c.params['ffn_width'] - 6144))
        self.assertEqual([len({(r[i], r[j]) for r in design}) for i, j in itertools.combinations(range(3), 2)],
                         [9, 11, 11])

    def test_dense_rotation_boundaries(self):
        levels = [(128, 512, 2048), (-1, 0, 1), (-1, 0, 1)]
        for rows in map(block_cases, suite(DENSE, 'rotation')):
            self.assertEqual({c.params['attention'] for c in rows}, {'mha', 'mqa', 'explicit'})
            self.assertEqual({c.params['norm'] for c in rows}, {'rmsnorm', 'layernorm'})
            design = []
            for c in rows:
                base = min(levels[0], key=lambda n: abs(n - c.tokens))
                design.append((base, c.tokens - base, c.params['ffn_width'] - 6144))
            for i, j in itertools.combinations(range(3), 2):
                self.assertTrue(set(itertools.product(levels[i], levels[j])) <=
                                {(r[i], r[j]) for r in design})
            self.assertIn((128, 2123, 6144), {(c.tokens, c.seed, c.params['ffn_width']) for c in rows})

    def test_moe_rotation_anchors(self):
        anchors = {
            QWEN: {(512, 128, 8, 2123, 768), (512, 128, 8, 2124, 768), (2048, 128, 8, 2124, 768)},
            DS: {(2048, 256, 8, 2124, 512), (4096, 256, 8, 2123, 512)},
        }
        for name, fixed in anchors.items():
            seen = set()
            for rows in map(block_cases, suite(name, 'rotation')):
                batch = {(c.tokens, c.params['experts'], c.params['topk'], c.seed, c.params['expert_width'])
                         for c in rows}
                self.assertTrue(fixed <= batch)
                self.assertFalse((batch - fixed) & seen)
                seen.update(batch)

    def test_instance_parameters_do_not_replace_methods_or_change_defaults(self):
        for name in (DS, QWEN):
            spec = MODELS[name]
            with self.subTest(model=name), patch.dict(vars(spec), torch=MagicMock(), device='npu:0', bf=None):
                a = spec.Model(128, 2123, experts=64, topk=2)
                b = spec.Model(128, 2123)
                self.assertEqual((a.num_experts, a.topk), (64, 2))
                self.assertEqual((b.num_experts, b.topk), (256 if name == DS else 128, 8))
                if name == DS:
                    self.assertTrue(callable(a.experts))

    def test_plan(self):
        args = runner.parse(['--model', 'all', '--suite', 'rotation'])
        self.assertIsNone(args.duration)
        self.assertEqual(Counter(j.round for j in args.plan), {1: 60, 2: 60, 3: 60})
        self.assertEqual([j.model for j in args.plan[:6]], list(MODELS)*2)
        for n, steps in enumerate((651, 651, 741), 1):
            one = runner.parse(['--model', 'all', '--suite', 'rotation', '--round', str(n)])
            self.assertEqual(one.plan, [j for j in args.plan if j.round == n])
            self.assertEqual(Counter(j.model for j in one.plan), {DENSE: 14, QWEN: 23, DS: 23})
            self.assertEqual(sum(3 * j.case.params.get('window', 1) for j in one.plan), steps)
            slots = [i for i, j in enumerate(one.plan, 1) if 'path' in j.case.params]
            self.assertEqual(slots, [10, 11, 12, 23, 24] if n == 3 else [10, 11, 12])
        last = runner.parse(['--model', QWEN, DS, '--suite', 'rotation', '--round', '3'])
        self.assertEqual(len(last.plan), 46)
        args = runner.parse(['--model', DENSE, '--seq-length', '127', '--ffn-width', '6143', '6145'])
        self.assertEqual(len(args.plan), 4)
        baseline = runner.parse(['--model', 'all', '--suite', 'baseline']).plan
        self.assertEqual([j.model for j in baseline], list(MODELS) * 18)
        self.assertEqual(len(set(offline.identity(j.describe()) for j in baseline)), 54)

    def test_suite_timing(self):
        for name, count in [('baseline', 54), ('rotation', 180)]:
            flags = ['--model', 'all', '--suite', name]
            args = runner.parse(flags)
            self.assertIsNone(args.duration)
            report = MagicMock(args=args, info=counters())
            with patch.object(runner, 'prepare'), patch.object(runner, 'run_case', return_value=None) as run:
                self.assertEqual(runner.execute(report), 'PASS')
            self.assertEqual([c.kwargs['seconds'] for c in run.call_args_list], [30] * count)
            self.assertEqual(runner.parse(flags + ['--case-duration', '7']).case_duration, 7)
        self.assertEqual(runner.parse([]).case_duration, 60)

    def test_moe_parameter_combinations(self):
        for name, width in ((QWEN, 768), (DS, 512)):
            levels = [(128, 512, 2048), (64, 128, 256), (2, 4, 8), (2123, 2124, 2125),
                      range(width - 2, width + 3)]
            for library in cases.SUITES:
                triples = set()
                for rows in suite(name, library):
                    design = [(c.tokens, c.params['experts'], c.params['topk'], c.seed, c.params['expert_width'])
                              for c in rows if 'path' not in c.params and c.tokens in levels[0]]
                    self.assertEqual(list(map(set, zip(*design))), list(map(set, levels)))
                    total = 0
                    for i, j in itertools.combinations(range(5), 2):
                        pairs = {(r[i], r[j]) for r in design}
                        total += len(pairs)
                        if library == 'rotation' or j < 3:
                            self.assertEqual(pairs, set(itertools.product(levels[i], levels[j])))
                    if library == 'baseline':
                        self.assertGreaterEqual(total, 91 if name == QWEN else 87)
                    else:
                        self.assertEqual(sum(c.tokens == 4096 for c in block_cases(rows)), int(name == DS))
                    triples.update(r[:3] for r in design)
                self.assertEqual(len(triples), 11 if library == 'baseline' else 27)
        args = runner.parse(['--expert-width', '767', '769', '--seq-length', '512', '--seed', '2123'])
        self.assertEqual([job.describe()['expert_width'] for job in args.plan], [767, 769])

    def test_moe_variants_and_replay(self):
        for name, width, slots in [(QWEN, 768, {9: 1856, 10: 2176}),
                                   (DS, 512, {9: 2048, 10: 2240, 11: 2304})]:
            expected = []
            baseline, = suite(name, 'baseline')
            for slot, t in slots.items():
                params = dict(experts=64, topk=8, expert_width=width)
                if name == DS:
                    params.update(q_rank=1535 if t == 2304 else 1536, kv_rank=513 if t == 2240 else 512,
                                  shared_width=511 if t == 2048 else 512)
                flags = ['--model', name, '--seq-length', str(t), '--seed', '2123']
                for key, value in params.items():
                    flags.extend(['--' + key.replace('_', '-'), str(value)])
                job, = runner.parse(flags).plan
                self.assertEqual(job.case, baseline[slot - 1])
                self.assertEqual(job.case.params, params)
                offline.identity(job.describe())
                expected.append(job.case)
            for library in cases.SUITES:
                variants = [c for c in itertools.chain(*suite(name, library))
                            if 'path' not in c.params
                            if c.tokens in MODELS[name].EXTRA_LENGTHS or
                            any(c.params[k] != default for k, (default, _) in MODELS[name].PARAMETERS.items()
                                if k in ('q_rank', 'kv_rank', 'shared_width'))]
                self.assertCountEqual(variants, expected)

    def test_reject_conflicts(self):
        for args in (['--expert-width', '765'], ['--model', DS, '--expert-width', '515'],
                     ['--suite', 'baseline', '--expert-width', '768'], ['--case-duration', '0'],
                     ['--model', 'all', '--topk', '4'], ['--model', DS, '--experts', '65'],
                     ['--model', QWEN, '--topk', '0'], ['--model', QWEN, '--seq-length', '127'],
                     ['--model', DENSE, '--ffn-width', '0'], ['--suite', 'rotation', '--seed', '1'],
                     ['--model', 'all', '--suite', 'rotation', '--round', '4'],
                     ['--model', QWEN, DS, '--suite', 'rotation', '--round', '4'],
                     ['--model', DENSE, '--attention', 'gqa'], ['--model', DENSE, '--norm', 'none'],
                     ['--model', DENSE, '--suite', 'baseline', '--attention', 'mha'],
                     ['--model', QWEN, '--attention', 'mqa'], ['--model', DS, '--norm', 'rmsnorm'],
                     ['--model', DS, '--seq-length', '2176'], ['--model', QWEN, '--seq-length', '2304'],
                     ['--model', QWEN, '--shared-width', '511'], ['--model', DS, '--q-rank', '1537'],
                     ['--model', DS, '--kv-rank', '511'], ['--model', DS, '--shared-width', '513'],
                     ['--model', DS, '--suite', 'rotation', '--kv-rank', '513'],
                     ['--round', '2'], ['--model', QWEN, QWEN]):
            with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                runner.parse(args)

    def test_preflight_invalid_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/DENSE/'baseline.json'
            path.parent.mkdir()
            row = dict(tokens=128, seed=2123, ffn_width=6144, attention='mha', norm='rmsnorm')
            for rows in ([], [row, row], [dict(row, seed=True)], [dict(row, attention=1)],
                         [dict(row, norm='none')], [dict(row, typo=2)], [dict(tokens=128)]):
                path.write_text(json.dumps(dict(model=DENSE, suite='baseline', rounds=[rows])))
                with self.assertRaises(ValueError):
                    cases.load_suite(DENSE, MODELS[DENSE], 'baseline', tmp)

    def test_shared_duration_and_finite_library(self):
        for options, expected in [([], [10]*54), (['--duration','23'], [10,10,3]),
                                  (['--duration','541'], [10]*54+[1])]:
            args = runner.parse(['--model', 'all', '--suite', 'baseline',
                                 '--case-duration', '10', *options])
            report = MagicMock(args=args)
            report.info = counters()
            calls = []
            def record(spec, case, output, **kwargs):
                calls.append(kwargs['seconds'])
                output.info['measured_s'] += kwargs['seconds']
            with patch.object(runner, 'prepare'), patch.object(runner, 'run_case', side_effect=record):
                self.assertEqual(runner.execute(report), 'PASS')
            self.assertEqual(calls, expected)

    def test_multimodel_error_and_report(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            stack.enter_context(patch.object(sys, 'argv', ['main.py', '--model', QWEN, DS, DENSE,
                                                        '--suite', 'baseline', '--smoke', '--no-digest', '--output', tmp]))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            for variant in itertools.chain.from_iterable(m.PATHS.values() for m in MODELS.values()):
                stack.enter_context(patch.object(variant, 'setup', return_value={'missing_ops': []}))
                stack.enter_context(patch.object(variant, 'Model', side_effect=lambda *a, window, **kw:
                                                MagicMock(run_window=lambda: [{} for _ in range(window)])))
            for spec in MODELS.values():
                stack.enter_context(patch.object(spec, 'setup', return_value={'missing_ops': []}))
                stack.enter_context(patch.object(spec, 'Model', return_value=spec))
                stack.enter_context(patch.object(spec, 'run', return_value={'x': 1}, create=True))
            stack.enter_context(patch.object(execution, 'nonfinite_keys', return_value=[]))
            stack.enter_context(patch.object(execution, 'mismatch_details', return_value={}))
            stack.enter_context(patch.object(execution, 'window_differences',
                                             side_effect=lambda spec, ref, rows: [[] for _ in rows]))
            diffs = stack.enter_context(patch.object(execution, 'differences'))
            diffs.side_effect = lambda *_: ['x'] if diffs.call_count == 2 else []
            self.assertEqual(runner.main(), 2)
            path, = Path(tmp).iterdir()
            info = json.loads((path/'summary.json').read_text())
            plan = json.loads((path/'plan.json').read_text())
            events = [json.loads(s) for s in (path/'events.jsonl').read_text().splitlines()]
            self.assertEqual((info['status'], info['cases'], info['steps'], info['errors']),
                             ('MISMATCH', 54, 1389, 1))
            self.assertEqual(info['args']['models'], [QWEN, DS, DENSE])
            for name, spec in MODELS.items():
                expected = {'block': spec.KEYS, **{p: v.KEYS for p, v in spec.PATHS.items()}}
                self.assertEqual(info['checkpoints'][name], expected)
            self.assertEqual([info['by_model'][m]['errors'] for m in (QWEN, DS, DENSE)], [1, 0, 0])
            done = [e for e in events if e['kind']=='CASE_DONE']
            self.assertEqual([e['case_errors'] for e in done], [1] + [0]*53)
            for event, job in zip(done, plan):
                self.assertEqual({k: event[k] for k in job}, job)


class TensorTests(unittest.TestCase):
    def test_reference_uses_whole_finite_snapshots(self):
        try:
            import torch
        except ImportError:
            self.skipTest('CPU torch unavailable')
        class Spec:
            KEYS = ('x', 'grad')
            DW = ('grad',)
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

    def test_rotation_smoke_with_reference_faults(self):
        """Replay all three rounds with tiny CPU tensors and real comparisons."""
        try:
            import torch
        except ImportError:
            self.skipTest('CPU torch unavailable')
        counter = itertools.count(1)

        def build(spec, *args, **kwargs):
            case = next(counter)
            calls = itertools.count(1)
            dtype = {'fp16': torch.float16, 'bf16': torch.bfloat16, 'fp32': torch.float32}[kwargs.get('precision', 'bf16')]

            def run():
                # First case: no consensus. Second: B and C agree.
                # Third: all measured steps differ, with a new checkpoint after step one.
                i = next(calls)
                value = {1: {2: 1, 3: 2}, 2: {2: 1}, 3: {4: 1, 5: 1, 6: 1}}.get(case, {}).get(i, 0)
                fp32 = getattr(spec, 'FP32', ())
                result = {k: torch.zeros(4, dtype=torch.float32 if k in fp32 else dtype)
                          for k in spec.KEYS}
                if value:
                    result[spec.DW[0]][-1] = value
                if case == 3 and i >= 5:
                    result[spec.DW[1]][0] = 1
                return result

            def run_window():
                return (run() for _ in range(kwargs['window']))

            return MagicMock(run=run, run_window=run_window)

        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            stack.enter_context(patch.object(sys, 'argv', [
                'main.py', '--model', 'all', '--suite', 'rotation', '--smoke', '--no-digest', '--output', tmp]))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            # MLA uses the torch module normally bound by device setup.
            stack.enter_context(patch.object(MODELS[DS].PATHS['mla'], 'torch', torch, create=True))
            for model in MODELS.values():
                for spec in (model, *model.PATHS.values()):
                    stack.enter_context(patch.object(spec, 'setup', return_value={'missing_ops': []}))
                    stack.enter_context(patch.object(spec, 'Model', side_effect=partial(build, spec)))
            self.assertEqual(runner.main(), 3)
            path, = Path(tmp).iterdir()
            s = json.loads((path/'summary.json').read_text())
            events = [json.loads(line) for line in (path/'events.jsonl').read_text().splitlines()]
            self.assertEqual((s['planned_cases'], s['cases'], s['skipped_cases'], s['steps']), (180, 179, 1, 2040))
            self.assertEqual((s['reference_errors'], s['errors'], s['total_errors']), (2, 3, 5))
            self.assertEqual([e['pair'] for e in events if e['kind']=='REFERENCE_ARBITRATION'], [None, 'BC'])
            self.assertEqual([e['case'] for e in events if e['kind']=='CASE_DONE'], list(range(2, 181)))
            self.assertEqual([e['case'] for e in events if e['kind']=='MISMATCH'], [3])
            self.assertEqual([e['case'] for e in events if e['kind']=='DETAIL'], [1, 2, 3])
            third = next(e for e in events if e['kind']=='CASE_DONE' and e['case']==3)
            k1, k2 = MODELS[third['model']].DW[:2]
            self.assertEqual(third['checkpoint_errors'], {k1: 3, k2: 2})
            self.assertEqual(third['error_signatures'], [
                {'keys': [k1, k2], 'count': 2}, {'keys': [k1], 'count': 1}])
            self.assertEqual((third['case_errors'], third['max_error_streak']), (3, 3))

    def test_routed_channel_resize(self):
        try:
            import torch
        except ImportError:
            self.skipTest('CPU torch unavailable')
        from sdc_lab.models._moe import resize_experts
        gu = torch.arange(48.).reshape(2, 3, 8)
        down = torch.arange(24.).reshape(2, 4, 3)
        for width in (3, 5):
            a, b = resize_experts(torch, gu, down, width)
            n = min(4, width)
            self.assertTrue(a.is_leaf and b.is_leaf and a.requires_grad and b.requires_grad)
            for x, y in zip(a.chunk(2, -1), gu.chunk(2, -1)):
                torch.testing.assert_close(x[..., :n], y[..., :n])
            torch.testing.assert_close(b[:, :n], down[:, :n])

    def test_norm1_gradient_precision_and_residual(self):
        try:
            import torch
        except ImportError:
            self.skipTest('CPU torch unavailable')
        from sdc_lab.models._common import Checkpoints, rms_norm
        x = torch.tensor([[1., 2., -3., 4.]], dtype=torch.bfloat16, requires_grad=True)
        dy = torch.tensor([[1., 2., 3., 4.]], dtype=x.dtype)
        a = x.detach().float().requires_grad_()
        grad, = torch.autograd.grad(rms_norm(a, x.dtype), a, dy)
        keys = ['dx', 'd_norm1', 'd_norm1_input_fp32', 'd_norm1_input']
        capture = Checkpoints([], keys)
        out = x + capture.norm1(x, x.dtype)
        values = capture.finish(torch, out, dy, x, (), [])
        rounded = grad.bfloat16()
        self.assertFalse(torch.equal(grad, rounded.float()))
        for key, expected in zip(keys, [dy + rounded, dy, grad, rounded]):
            self.assertEqual(values[key].dtype, expected.dtype)
            self.assertTrue(torch.equal(values[key], expected), key)

    def test_norm2_branch_excludes_residual(self):
        try:
            import torch
        except ImportError:
            self.skipTest('CPU torch unavailable')
        from sdc_lab.models._common import Checkpoints, rms_norm
        h = torch.tensor([[1., 2., -3., 4.]], dtype=torch.bfloat16, requires_grad=True)
        dy = torch.tensor([[1., 2., 3., 4.]], dtype=h.dtype)
        a = h.detach().float().requires_grad_()
        grad, = torch.autograd.grad(rms_norm(a, h.dtype), a, dy)
        branch = grad.bfloat16()
        capture = Checkpoints([], ['dx', 'd_norm2', 'd_norm2_input_fp32', 'd_norm2_input'])
        out = h + capture.norm2(h, h.dtype)
        values = capture.finish(torch, out, dy, h, (), [])
        self.assertEqual(values['d_norm2_input_fp32'].dtype, torch.float32)
        self.assertTrue(torch.equal(values['d_norm2_input_fp32'], grad))
        self.assertFalse(torch.equal(grad, branch.float()))
        self.assertTrue(torch.equal(values['d_norm2_input'], branch))
        self.assertTrue(torch.equal(values['d_norm2'], dy))
        self.assertTrue(torch.equal(values['dx'], branch + dy))

    def test_single_bit_masked_by_cast_or_silu_backward(self):
        try:
            import torch
        except ImportError:
            self.skipTest('CPU torch unavailable')
        from sdc_lab.models._common import Checkpoints
        from sdc_lab.compare import differences, mismatch_details

        class Probe(Checkpoints):
            def __call__(self, name, x):
                if name == self.site:
                    def flip(grad):
                        changed = grad.contiguous().clone()
                        raw = torch.int32 if changed.dtype == torch.float32 else torch.int16
                        changed.view(raw).view(-1)[0] ^= 1
                        return changed
                    x.register_hook(flip)
                return super().__call__(name, x)

        for site in ('norm2_input_fp32', 'silu', 'shared_silu'):
            with self.subTest(site=site):
                class Spec:
                    KEYS = ['dx', 'd_' + site]
                    DW = []
                    FP32 = ('d_norm2_input_fp32',)

                def run(inject):
                    capture = Probe([], Spec.KEYS)
                    capture.site = site if inject else None
                    x = torch.tensor([[.25, 2., -3., 4.]], dtype=torch.bfloat16, requires_grad=True)
                    if site == 'norm2_input_fp32':
                        out = capture.norm2(x, x.dtype)
                    else:
                        out = capture.swiglu(x, torch.full_like(x, 7.), shared=site == 'shared_silu')
                    return capture.finish(torch, out, torch.ones_like(out), x, (), [])

                ref, got = run(False), run(True)
                key = 'd_' + site
                self.assertEqual(differences(Spec, ref, got), [key])
                detail = mismatch_details(Spec, key, ref[key], got[key])
                self.assertEqual(detail['count'], 1)
                self.assertEqual(int(detail['first']['xor'], 16), 1)

    def test_mixed_precision_details(self):
        try:
            import torch
        except ImportError:
            self.skipTest('CPU torch unavailable')
        from sdc_lab.compare import differences, mismatch_details, nonfinite_keys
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
        try:
            import torch
        except ImportError:
            self.skipTest('CPU torch unavailable')
        from sdc_lab.compare import differences, mismatch_details
        class Spec:
            KEYS = DW = ['grad']
        for shape in ((2, 6), (3, 5)):
            ref = torch.zeros(shape, dtype=torch.bfloat16)
            for pos in ((0, shape[1]-1), (1, 0), (shape[0]-1, shape[1]-1)):
                got = ref.clone()
                got[pos] = -0.0
                self.assertEqual(differences(Spec, {'grad':ref}, {'grad':got}), ['grad'])
                detail = mismatch_details(Spec, 'grad', ref, got)
                self.assertEqual((detail['count'], detail['first']['index']), (1, list(pos)))

    @unittest.skipUnless(os.getenv('SUITE_TEST_DEVICE'), 'Set SUITE_TEST_DEVICE for NPU verification')
    def test_configured_models(self):
        import torch
        from sdc_lab.compare import differences, nonfinite_keys
        for spec in MODELS.values():
            spec.setup(int(os.environ['SUITE_TEST_DEVICE']))
        seen = set()
        for job in itertools.chain.from_iterable(
                runner.parse(['--model', 'all', '--suite', name]).plan for name in cases.SUITES):
            key = job.model, identity(job.case)
            if key in seen:
                continue
            seen.add(key)
            case = job.case
            spec = cases.spec_for(MODELS[job.model], case.params.get('path'))
            with self.subTest(**job.describe()):
                if 'path' in case.params:
                    spec.setup(int(os.environ['SUITE_TEST_DEVICE']))
                model = spec.Model(case.tokens, case.seed, **case.params)
                ref = model.run()
                if 'path' in case.params:
                    self.assertEqual(nonfinite_keys(spec.KEYS, ref), [])
                    self.assertEqual(differences(spec, ref, model.run()), [])
                    del model, ref
                    continue
                for branch in ('d_norm1_input', 'd_norm2_input'):
                    fp32 = ref[branch + '_fp32']
                    bf16 = ref[branch]
                    self.assertEqual(fp32.dtype, torch.float32)
                    self.assertEqual(bf16.dtype, torch.bfloat16)
                    self.assertEqual(fp32.shape, model.x.shape)
                    self.assertTrue(torch.equal(fp32.bfloat16(), bf16))
                    del fp32, bf16
                gate = 'd_gate_up' if job.model == DENSE else 'd_gmm1'
                self.assertEqual(ref['d_silu'].shape, ref[gate].chunk(2, -1)[0].shape)
                if job.model == DS:
                    self.assertEqual(ref['d_shared_silu'].shape, ref['d_shared_gate'].chunk(2, -1)[0].shape)
                if job.model == DENSE:
                    kv = spec.D if case.params['attention'] == 'mqa' else spec.H
                    self.assertEqual(ref['dWqkv'].shape, (spec.H, spec.H + 2 * kv))
                    for key in ('K', 'V', 'd_K', 'd_V'):
                        self.assertEqual(ref[key].shape, (case.tokens, kv))
                    self.assertEqual(tuple(ref['dWgate_up'].shape), (2048, 2*case.params['ffn_width']))
                else:
                    width, experts = case.params['expert_width'], case.params['experts']
                    if job.model == QWEN:
                        self.assertEqual(ref['d_prob'].shape, (case.tokens, model.topk))
                        self.assertEqual(ref['d_swiglu'].shape, (case.tokens * model.topk, width))
                        for key in ('d_prob', 'd_swiglu'):
                            self.assertEqual(ref[key].dtype, torch.bfloat16)
                    self.assertEqual(tuple(ref['dW1'].shape), (experts, 2048, 2 * width))
                    self.assertEqual(tuple(ref['dW2'].shape), (experts, width, 2048))
                    if job.model == DS:
                        q, kv, shared = (case.params[k] for k in ('q_rank', 'kv_rank', 'shared_width'))
                        self.assertEqual(ref['dWqa'].shape, (2048, q))
                        self.assertEqual(ref['dWqb'].shape, (q, spec.HEADS * spec.QK))
                        self.assertEqual(ref['dWkva'].shape, (2048, kv + spec.ROPE))
                        self.assertEqual(ref['dWkvb'].shape, (kv, spec.HEADS * (spec.NOPE + spec.VALUE)))
                        self.assertEqual(ref['dWs1'].shape, (2048, 2 * shared))
                        self.assertEqual(ref['dWs2'].shape, (shared, 2048))
                    self.assertEqual(ref['gmm1'].size(0), case.tokens * case.params['topk'])
                self.assertEqual(nonfinite_keys(spec.KEYS, ref), [])
                self.assertEqual(differences(spec, ref, model.run()), [])
                del model, ref
        print("Verified distinct parameter sets:", len(seen))
