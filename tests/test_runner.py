"""Exercise the shared runner without importing torch or using a device."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from sdc_lab import execution, runner


class Example:
    LENGTHS = (16, 32)
    SMOKE_LENGTH = 16
    KEYS = ['value']
    DW = []

    @staticmethod
    def setup(index):
        return {'missing_ops': []}

    class Model:
        def __init__(self, tokens, seed):
            self.value = tokens + seed

        def run(self):
            return {'value': self.value}


class RunnerTests(unittest.TestCase):
    def test_qwen_defaults(self):
        args = runner.parse([])
        spec = runner.MODELS[args.model]
        self.assertEqual(args.model, 'simplified_qwen3')
        self.assertEqual(args.seq_length, [128, 512, 2048, 4096])
        self.assertEqual(args.seed, [2123, 2124])
        self.assertEqual(len(set(spec.KEYS)), 21)
        self.assertEqual(len(spec.DW), 5)

    def test_model_specific_arguments(self):
        with patch.dict(runner.MODELS, example=Example):
            self.assertEqual(runner.parse(['--model', 'example', '--smoke']).seq_length, [16])
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                runner.parse(['--model', 'example', '--seq-length', '512'])

    def simulate(self, hits=(), extra=()):
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            stack.enter_context(patch.dict(runner.MODELS, example=Example))
            stack.enter_context(patch.object(sys, 'argv', [
                'main.py', '--output', tmp, '--model', 'example', '--smoke', *extra]))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            stack.enter_context(patch.object(execution, 'nonfinite_keys', return_value=[]))
            stack.enter_context(patch.object(execution, 'mismatch_details', return_value={}))
            diffs = stack.enter_context(patch.object(execution, 'differences', return_value=[]))
            diffs.side_effect = lambda *_: ['value'] if diffs.call_count in hits else []
            code = runner.main()
            report, = Path(tmp).glob('example_*/summary.json')
            events = report.with_name('events.jsonl').read_text(encoding='utf-8')
            return code, json.loads(report.read_text(encoding='utf-8')), [
                json.loads(line) for line in events.splitlines()]

    def test_second_model_rotation(self):
        code, summary, events = self.simulate(extra=['--seq-length', '16', '32', '--seed', '3', '5'])
        self.assertEqual((code, summary['model'], summary['steps']), (0, 'example', 12))
        self.assertEqual([e['case'] for e in events if e['kind'] == 'CASE_DONE'], [1, 2, 3, 4])
        self.assertEqual([(e['tokens'], e['seed']) for e in events if e['kind'] == 'CASE_DONE'],
                         [(16, 3), (16, 5), (32, 3), (32, 5)])

    def test_each_model_binds_requested_device(self):
        for name, spec in runner.MODELS.items():
            with self.subTest(model=name), patch.dict(vars(spec)):
                torch = MagicMock()
                torch.__version__ = 'mock'
                torch.autograd.Function = object
                torch.npu.device_count.return_value = 4
                with patch.dict(sys.modules, torch=torch, torch_npu=MagicMock()):
                    env = spec.setup(2)
                torch.npu.set_device.assert_called_once_with(2)
                torch.use_deterministic_algorithms.assert_called_once_with(True)
                self.assertEqual(env['missing_ops'], [])

    def test_device_setup_failure_is_reported(self):
        with patch.object(Example, 'setup', side_effect=RuntimeError('device unavailable')) as setup:
            with contextlib.redirect_stderr(io.StringIO()) as stderr:
                code, summary, events = self.simulate(extra=['--device', '2'])
        setup.assert_called_once_with(2)
        self.assertIn('device unavailable', stderr.getvalue())
        self.assertEqual((code, summary['status'], summary['steps']), (1, 'RUNTIME_ERROR', 0))
        self.assertEqual(events[-1]['kind'], 'END')

    def test_unstable_reference_stops(self):
        code, summary, _ = self.simulate(hits=[1])
        self.assertEqual((code, summary['status'], summary['steps']), (3, 'UNSTABLE_REFERENCE', 0))

    def test_transient_mismatch_preserved(self):
        code, summary, events = self.simulate(hits=[6])
        self.assertEqual((code, summary['steps'], summary['errors']), (2, 3, 1))
        self.assertEqual(next(e['mismatches'] for e in events if e['kind'] == 'RECHECK'), [[], [], []])

    def test_repeated_mismatch_stops(self):
        code, summary, _ = self.simulate(hits=[6, 7, 8, 9])
        self.assertEqual((code, summary['steps'], summary['status']), (2, 1, 'MISMATCH'))
