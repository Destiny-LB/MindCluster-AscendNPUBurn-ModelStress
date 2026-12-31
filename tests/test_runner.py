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
    name = 'example'
    scope = 'full'

    @classmethod
    def configured(cls, scope, layers):
        return cls

    LENGTHS = (16, 32)
    DEFAULT_LENGTH = 16
    SEEDS = (7,)
    SMOKE_SEED = 3
    PARAMETERS = {}
    blocks = ('example',)
    SMOKE_LENGTH = 16
    KEYS = ['loss']
    DW = []

    @staticmethod
    def setup(index):
        return {'missing_ops': []}

    @staticmethod
    def describe():
        return dict(checkpoints=1)

    @staticmethod
    def build(tokens, seed):
        return Example.Model(tokens + seed)

    class Model:
        weights = ()

        def __init__(self, value):
            self.loss = MagicMock()
            self.loss.item.return_value = value
            self.loss.numel.return_value = 1
            self.loss.element_size.return_value = 4

        def run(self):
            return {'loss': self.loss}


class RunnerTests(unittest.TestCase):
    def test_model_specific_arguments(self):
        with patch.dict(runner.MODELS, example=Example):
            self.assertEqual(runner.parse(['--model', 'example', '--smoke']).plan[0].tokens, 16)
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                runner.parse(['--model', 'example', '--seq-length', '512'])

    def simulate(self, hits=(), extra=(), *, nonfinite=(), smoke=True):
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            stack.enter_context(patch.dict(runner.MODELS, example=Example))
            stack.enter_context(patch.object(sys, 'argv', [
                'main.py', '--no-digest', '--output', tmp, '--model', 'example', '--scope', 'full',
                *(['--smoke'] if smoke else []), *extra]))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            invalid = stack.enter_context(patch.object(execution, 'nonfinite_keys'))
            invalid.side_effect = lambda *_: ['loss'] if invalid.call_count in nonfinite else []
            stack.enter_context(patch.object(execution, 'mismatch_details', return_value={}))
            diffs = stack.enter_context(patch.object(execution, 'differences', return_value=[]))
            diffs.side_effect = lambda *_: ['loss'] if diffs.call_count in hits else []
            code = runner.main()
            report, = Path(tmp).glob('example_*/summary.json')
            events = report.with_name('events.jsonl').read_text(encoding='utf-8')
            return code, json.loads(report.read_text(encoding='utf-8')), [
                json.loads(line) for line in events.splitlines()]

    def test_length_and_seed_product(self):
        code, summary, events = self.simulate(extra=['--seq-length', '16', '32', '--seed', '3', '5'])
        self.assertEqual((code, summary['model'], summary['steps']), (0, 'example', 12))
        self.assertEqual([e['case'] for e in events if e['kind'] == 'CASE_DONE'], [1, 2, 3, 4])
        self.assertEqual([(e['tokens'], e['seed']) for e in events if e['kind'] == 'CASE_DONE'],
                         [(16, 3), (16, 5), (32, 3), (32, 5)])

    def test_each_case_gets_requested_seconds_after_setup(self):
        clock = [0.]

        def build(tokens, seed):
            clock[0] += seed  # Different setup costs must not affect measurement.
            return Example.Model(tokens + seed)

        def run(model):
            clock[0] += 1.
            return {'loss': model.loss}

        with patch('time.monotonic', side_effect=lambda: clock[0]), \
                patch.object(Example, 'build', build), patch.object(Example.Model, 'run', run):
            code, s, events = self.simulate(extra=['--case-duration', '2', '--seed', '3', '5'], smoke=False)
        self.assertEqual((code, s['cases'], s['measured_s'], s['wall_s']), (0, 2, 4., 18.))
        self.assertEqual(s['args']['case_duration'], 2)
        self.assertEqual([e['budget_s'] for e in events if e['kind'] == 'READY'], [2, 2])
        self.assertEqual([e['elapsed_s'] for e in events if e['kind'] == 'CASE_DONE'], [2., 2.])

    def test_mismatch_evidence_does_not_shorten_measurement(self):
        clock = [0.]
        original = runner.Report.event

        def event(report, kind, **fields):
            if kind == 'DETAIL':
                clock[0] += 10.
            return original(report, kind, **fields)

        def run(model):
            clock[0] += .75
            return {'loss': model.loss}

        with patch('time.monotonic', side_effect=lambda: clock[0]), \
                patch.object(runner.Report, 'event', event), patch.object(Example.Model, 'run', run):
            code, s, events = self.simulate(hits=[2], extra=['--case-duration', '2'], smoke=False)
        self.assertEqual((code, s['steps'], s['measured_s'], s['wall_s']), (2, 3, 2.25, 14.5))
        self.assertEqual(events[-2]['case_errors'], 1)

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

    def test_clean_pair_needs_no_third_candidate(self):
        with patch.object(Example.Model, 'run', return_value=Example.Model(1).run()) as run:
            code, summary, events = self.simulate()
        self.assertEqual(run.call_count, 1 + 2 + 3)  # warmup, reference, smoke
        self.assertEqual((code, summary['total_errors']), (0, 0))
        ready, = [e for e in events if e['kind'] == 'READY']
        self.assertEqual((ready['pair'], ready['reference_runs']), ('AB', 2))

    def test_recovered_reference_is_still_reported(self):
        for hits, pair in [([1, 3], 'AC'), ([1, 2], 'BC')]:
            with self.subTest(pair=pair):
                code, s, events = self.simulate(hits=hits)
                self.assertEqual((code, s['status'], s['steps']), (2, 'MISMATCH', 3))
                self.assertEqual((s['reference_errors'], s['errors'], s['total_errors']), (1, 0, 1))
                self.assertEqual(s['by_model']['example']['reference_errors'], 1)
                self.assertEqual([e['kind'] for e in events[2:5]],
                                 ['REFERENCE_MISMATCH', 'DETAIL', 'REFERENCE_ARBITRATION'])
                self.assertEqual(events[4]['pair'], pair)
                self.assertEqual(events[-2]['case_reference_errors'], 1)

    def test_unstable_reference_skips_then_continues(self):
        code, s, events = self.simulate(hits=[1, 2, 3], extra=['--seq-length', '16', '32'])
        self.assertEqual((code, s['status'], s['steps']), (3, 'UNSTABLE_REFERENCE', 3))
        self.assertEqual((s['cases'], s['skipped_cases'], s['planned_cases']), (1, 1, 2))
        self.assertEqual(s['by_model']['example']['skipped_cases'], 1)
        self.assertEqual([e['tokens'] for e in events if e['kind']=='CASE_SKIPPED'], [16])
        self.assertEqual([e['tokens'] for e in events if e['kind']=='CASE_DONE'], [32])

    def test_nonfinite_pair_cannot_win(self):
        code, s, events = self.simulate(nonfinite=[1, 2], hits=[2, 3])
        self.assertEqual((code, s['steps'], s['skipped_cases'], s['reference_errors']), (3, 0, 1, 1))
        self.assertEqual([e['candidate'] for e in events if e['kind']=='NONFINITE_REFERENCE'], ['A', 'B'])
        self.assertIsNone(next(e['pair'] for e in events if e['kind']=='REFERENCE_ARBITRATION'))

    def test_unmeasurable_timed_plan_ends_after_one_cycle(self):
        code, s, events = self.simulate(hits=range(1, 7), smoke=False,
                                        extra=['--case-duration', '1', '--seq-length', '16', '32', '--seed', '7'])
        self.assertEqual((code, s['steps'], s['skipped_cases'], s['measured_s']), (3, 0, 2, 0))
        self.assertEqual(events[-2]['kind'], 'NO_MEASURABLE_CASES')

    def test_stop_on_reference_error(self):
        for hits, code in [([1, 2], 2), ([1, 2, 3], 3)]:
            actual, s, events = self.simulate(hits=hits, extra=['--stop-on-error', '--seq-length', '16', '32'])
            self.assertEqual((actual, s['steps'], s['reference_errors']), (code, 0, 1))
            self.assertEqual([e['tokens'] for e in events if e['kind']=='INIT'], [16])

    def test_reference_and_measured_errors_separate(self):
        code, s, _ = self.simulate(hits=[1, 2, 4])
        self.assertEqual((code, s['reference_errors'], s['errors'], s['total_errors']), (2, 1, 1, 2))

    def test_transient_mismatch_preserved(self):
        code, summary, events = self.simulate(hits=[2])
        self.assertEqual((code, summary['steps'], summary['errors']), (2, 3, 1))
        self.assertNotIn('RECHECK', [e['kind'] for e in events])
        self.assertEqual(events[-2]['case_error_rate'], 1 / 3)

    def test_repeated_mismatches_continue_and_reset_per_case(self):
        with patch.object(Example.Model, 'run', return_value=Example.Model(1).run()) as run:
            code, s, events = self.simulate(hits=[2, 3, 4, 6, 8], extra=['--seq-length', '16', '32'])
        self.assertEqual(run.call_count, 2 * (1 + 2 + 3))
        self.assertEqual((code, s['cases'], s['steps'], s['errors']), (2, 2, 6, 5))
        self.assertEqual([e['case'] for e in events if e['kind']=='DETAIL'], [1, 2])
        self.assertEqual([e['case'] for e in events if e['kind']=='MISMATCH'], [1, 2])
        done = [e for e in events if e['kind']=='CASE_DONE']
        self.assertEqual([e['case_errors'] for e in done], [3, 2])
        self.assertEqual([e['max_error_streak'] for e in done], [3, 1])
        self.assertEqual(done[1]['checkpoint_errors'], {'loss': 2})

    def test_explicit_stop_after_first_detail(self):
        with patch.object(Example.Model, 'run', return_value=Example.Model(1).run()) as run:
            code, s, events = self.simulate(hits=[3], extra=['--stop-on-error'])
        self.assertEqual((code, run.call_count, s['steps'], s['errors']), (2, 5, 2, 1))
        self.assertEqual([e['kind'] for e in events[-3:]], ['MISMATCH', 'DETAIL', 'END'])
        self.assertEqual(events[-2]['case_step'], 2)

    def test_high_error_rate_does_not_multiply_work_or_log_volume(self):
        # Simulate 10,000 steps at 1 ms per run, every fifth step clean.
        with patch.object(Example.Model, 'run', return_value=Example.Model(1).run()) as run, \
                patch('time.monotonic') as clock:
            clock.side_effect = lambda: max(0, run.call_count - 3) / 1000
            hits = {i+1 for i in range(1, 10001) if i % 5}
            code, s, events = self.simulate(
                hits=hits, extra=['--case-duration', '10', '--seq-length', '16', '--seed', '7'], smoke=False)
        self.assertEqual((code, run.call_count, s['steps'], s['errors']), (2, 10003, 10000, 8000))
        self.assertEqual([e['kind'] for e in events],
                         ['ENV', 'INIT', 'READY', 'MISMATCH', 'DETAIL', 'CASE_DONE', 'END'])
        self.assertEqual(events[-2]['max_error_streak'], 4)
        self.assertEqual(events[-2]['case_error_rate'], 0.8)
        self.assertEqual(events[-2]['checkpoint_errors'], {'loss': 8000})
