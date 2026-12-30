"""Exercise independent reports and malformed data without a device or torch."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch
import uuid

from sdc_lab import digests, offline, runner
from sdc_lab.models import MODELS


def write(path, obj):
    path.write_text(json.dumps(obj), encoding='utf-8')


def tensor(value='a'):
    return dict(dtype='torch.bfloat16', shape=[4], sha256=value * 64)


class OfflineTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.ref = self.report('ref')

    def report(self, name, seeds=(1, 2), *, suite='rotation', rounds=(1, 2), repeat=1,
               device='Ascend910B4', status='PASS'):
        path = self.root / name
        path.mkdir()
        model = 'simplified_ds'
        spec = MODELS[model]
        plan = [dict(model=model, round=r, slot=i, seed=seed, tokens=128,
                     experts=256, topk=8, expert_width=512, q_rank=1536, kv_rank=512, shared_width=512)
                for i, (seed, r) in enumerate(zip(seeds, rounds), 1)]
        uid = uuid.uuid4().hex
        summary = dict(run_id=uid, status=status, args=dict(models=[model], suite=suite, label=name),
                       checkpoints={model: {'block': spec.KEYS}},
                       steps=repeat * len(plan) * 3, cases=repeat * len(plan), planned_cases=len(plan),
                       errors=0, total_errors=0, reference_errors=0, skipped_cases=0,
                       env=dict(device_name=device, arch='aarch64', python='3.11', torch='t', torch_npu='n'),
                       digests=dict(cases=repeat * len(plan), algorithm='sha256', cann='9.1',
                                    driver='26', models_sha256='d' * 64))
        write(path / 'plan.json', plan)
        write(path / 'summary.json', summary)
        with (path / 'digests.jsonl').open('w', encoding='utf-8') as fp:
            for i, job in enumerate(plan * repeat):
                inputs = {k: tensor() for k in spec.INPUTS}
                inputs.update({'weight.' + k[1:]: tensor() for k in spec.DW})
                row = dict(job, run_id=uid, case=i+1, cycle=1+i//len(plan), pair='AB', inputs=inputs,
                           outputs={k: dict(tensor(), dtype='torch.float32') if k in spec.FP32 else tensor()
                                    for k in spec.KEYS})
                print(json.dumps(row), file=fp)
        return path

    def edit(self, path, change):
        f = path / 'digests.jsonl'
        rows = list(map(json.loads, f.read_text().splitlines()))
        change(rows)
        f.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')

    def test_branch_gradient_digests_and_precision(self):
        target = self.report('other')
        for key in ('d_norm1_input_fp32', 'd_norm1_input', 'd_norm2_input_fp32', 'd_norm2_input',
                    'd_silu', 'd_shared_silu'):
            with self.subTest(key=key):
                def change(rows):
                    rows[0]['outputs'][key]['sha256'] = 'b' * 64
                self.edit(target, change)
                result = offline.evaluate(self.ref, [target])
                self.assertEqual(result['status'], 'MISMATCH')
                self.assertEqual(result['targets'][0]['cases'][0]['keys'], [key])
                self.edit(target, lambda rows: rows[0]['outputs'][key].update(sha256='a' * 64))
        for key in ('d_norm1_input_fp32', 'd_norm2_input_fp32'):
            with self.subTest(wrong_dtype=key):
                self.edit(target, lambda rows: rows[0]['outputs'][key].update(dtype='torch.bfloat16'))
                result = offline.evaluate(self.ref, [target])
                self.assertEqual(result['status'], 'INCONCLUSIVE')
                self.assertIn(key, result['targets'][0]['error'])
                self.edit(target, lambda rows: rows[0]['outputs'][key].update(dtype='torch.float32'))

    def test_router_score_digest_and_precision(self):
        target = self.report('other')
        def change(rows):
            rows[0]['outputs']['router_scores']['sha256'] = 'b' * 64
        self.edit(target, change)
        result = offline.evaluate(self.ref, [target])
        self.assertEqual(result['status'], 'MISMATCH')
        self.assertEqual(result['targets'][0]['cases'][0]['keys'], ['router_scores'])
        self.edit(target, lambda rows: rows[0]['outputs'].update(router_scores=tensor()))
        result = offline.evaluate(self.ref, [target])
        self.assertEqual(result['status'], 'INCONCLUSIVE')
        self.assertIn('router_scores', result['targets'][0]['error'])

    def test_label_must_be_present_but_may_be_empty(self):
        target = self.report('other')
        path = target / 'summary.json'
        summary = offline.read(path)
        summary['args']['label'] = ''
        write(path, summary)
        self.assertEqual(offline.evaluate(self.ref, [target])['status'], 'PASS')
        for value in (None, 7, False):
            summary['args']['label'] = value
            write(path, summary)
            self.assertRaisesRegex(ValueError, 'label', offline.Snapshot, target)
        del summary['args']['label']
        write(path, summary)
        self.assertEqual(offline.evaluate(target, [self.ref])['status'], 'INCONCLUSIVE')
        result = offline.evaluate(self.ref, [target])
        self.assertEqual(result['status'], 'INCONCLUSIVE')
        self.assertIn('label', result['targets'][0]['error'])

    def test_unknown_versions_cannot_match(self):
        other = self.report('other')
        for value in ('unknown', ' UNKNOWN ', '  ', None):
            with self.subTest(version=value):
                for folder in (self.ref, other):
                    path = folder / 'summary.json'
                    summary = offline.read(path)
                    summary['env']['torch_npu'] = value
                    write(path, summary)
                result = offline.evaluate(self.ref, [other])
                self.assertEqual(result['status'], 'INCONCLUSIVE')
                self.assertIn('torch_npu', result['error'])

    def test_checkpoint_manifest_must_match_plan_and_model(self):
        model = 'simplified_ds'
        keys = MODELS[model].KEYS
        other = self.report('other')
        path = other / 'summary.json'
        summary = offline.read(path)
        for manifest in (None, {}, {model: keys}, {model: {}}, {model: {'mla': keys}},
                         {model: {'block': keys, 'mla': []}},
                         {model: {'block': keys}, 'extra': {}},
                         {model: {'block': keys[:-1]}}, {model: {'block': keys + ['extra']}},
                         {model: {'block': keys[:-1] + [keys[0]]}}):
            with self.subTest(manifest=manifest):
                summary['checkpoints'] = manifest
                write(path, summary)
                row = offline.evaluate(self.ref, [other])['targets'][0]
                self.assertEqual((row['status'], row['compared_cases']), ('INCONCLUSIVE', 0))
                self.assertIn('checkpoints', row['error'])
        del summary['checkpoints']
        write(path, summary)
        self.assertEqual(offline.evaluate(other, [self.ref])['status'], 'INCONCLUSIVE')
        self.assertEqual(offline.evaluate(self.ref, [other])['status'], 'INCONCLUSIVE')

    def test_order_and_steps_are_irrelevant(self):
        target = self.report('other', seeds=(2, 1), rounds=(2, 1))
        summary = offline.read(target / 'summary.json')
        summary['steps'] = 100
        write(target / 'summary.json', summary)
        result = offline.evaluate(self.ref, [target])
        self.assertEqual(result['status'], 'PASS')
        self.assertEqual([c['target_case'] for c in result['targets'][0]['cases']], [2, 1])

    def test_plan_environment_and_multiplicity(self):
        targets = [self.report('other', suite='baseline'), self.report('short', seeds=(1,)),
                   self.report('other_round', rounds=(1, 1)), self.report('more', repeat=2),
                   self.report('other_card', device='Ascend910B2C')]
        result = offline.evaluate(self.ref, targets)
        for row in result['targets']:
            self.assertEqual((row['status'], row['compared_cases']), ('INCOMPATIBLE', 0))
        self.assertEqual(result['targets'][1]['missing'][0]['seed'], 2)
        self.assertEqual(len(result['targets'][3]['extra']), 2)

    def test_input_takes_priority_and_outputs_name_keys(self):
        other = self.report('other')
        def change(rows):
            rows[0]['inputs']['weight.W1'] = tensor('b')
            rows[0]['outputs']['dW1'] = tensor('b')
            rows[1]['outputs']['dW1'] = tensor('c')
            rows[1]['outputs']['d_gmm1'] = tensor('c')
        self.edit(other, change)
        result = offline.evaluate(self.ref, [other])
        self.assertEqual(result['status'], 'MISMATCH')
        first, second = result['targets'][0]['cases']
        self.assertEqual((first['status'], first['keys']), ('INPUT_MISMATCH', ['weight.W1']))
        self.assertEqual(second['keys'], ['dW1', 'd_gmm1'])

    def test_missing_partial_duplicate_corrupt_and_failed(self):
        targets = [self.ref, self.root / 'missing', self.report('failed', status='MISMATCH')]
        for i, change in enumerate([
                lambda rows: rows.pop(), lambda rows: rows.append(rows[0]),
                lambda rows: rows[0]['inputs'].pop('bias'), lambda rows: rows[0]['outputs'].pop('dW1'),
                lambda rows: rows[1].update(pair='AC'), lambda rows: rows[0].update(run_id='bad'),
                lambda rows: rows[1].update(seed=0), lambda rows: rows[0]['outputs'].update(out=tensor('z'))]):
            target = self.report('bad' + str(i))
            self.edit(target, change)
            targets.append(target)
        result = offline.evaluate(self.ref, targets)
        self.assertEqual(result['counts'], {'INCONCLUSIVE': len(targets)})
        self.assertEqual(offline.evaluate(targets[2], [self.ref])['targets'], [])

    def test_cli_standard_library_only(self):
        target = self.report('target')
        self.edit(target, lambda rows: rows[1]['inputs'].update(x=tensor('d')))
        out = self.root / 'out'
        cmd = [sys.executable, '-B', '-S', str(Path(__file__).resolve().parents[1] / 'main.py'),
               '--compare', '--reference', str(self.ref), '--target', str(target),
               str(self.report('pass')), str(self.root / 'missing'), '--output', str(out)]
        process = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(process.returncode, 2, process.stderr)
        report, = out.glob('compare_*/summary.json')
        self.assertEqual(offline.read(report)['counts'], {'INPUT_MISMATCH': 1, 'PASS': 1, 'INCONCLUSIVE': 1})


class WriterTests(unittest.TestCase):
    def simulate(self, fail):
        spec = MODELS['simplified_dense']
        model = MagicMock()
        model.weights = [MagicMock() for _ in spec.DW]
        model.run.return_value = {k: MagicMock() for k in spec.KEYS}
        for t in [*model.weights, *model.run.return_value.values(), *(getattr(model, k) for k in spec.INPUTS)]:
            t.numel.return_value = 4
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            stack.enter_context(patch.dict(sys.modules, torch=MagicMock()))
            stack.enter_context(patch.object(spec, 'setup', return_value=dict(missing_ops=[])))
            stack.enter_context(patch.object(spec, 'Model', return_value=model))
            stack.enter_context(patch('sdc_lab.execution.nonfinite_keys', return_value=[]))
            stack.enter_context(patch('sdc_lab.execution.differences', return_value=[]))
            stack.enter_context(patch.object(digests, 'fingerprint', return_value=tensor(),
                                             side_effect=RuntimeError('worker failure') if fail else None))
            stack.enter_context(patch.object(sys, 'argv', ['main.py', '--smoke', '--model',
                                                           'simplified_dense', '--output', tmp]))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
            code = runner.main()
            folder, = Path(tmp).iterdir()
            summary = offline.read(folder / 'summary.json')
            if fail:
                self.assertEqual((code, summary['status']), (1, 'RUNTIME_ERROR'))
                self.assertIn('worker failure', (folder / 'error.log').read_text())
            else:
                self.assertEqual((code, summary['digests']['cases']), (0, 1))
                row = offline.read(folder / 'digests.jsonl')
                self.assertEqual((len(row['inputs']), len(row['outputs'])), (9, 28))
                self.assertEqual(row['run_id'], summary['run_id'])

    def test_collection_default(self):
        self.simulate(False)

    def test_worker_failure_fails_run(self):
        self.simulate(True)
