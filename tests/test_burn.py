"""Contract tests for the adapter, without loading hardware dependencies."""
import contextlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

from sdc_lab import burn, execution
from sdc_lab.models import MODELS


class Toy:
    KEYS = ['out']
    LENGTHS = (64, 128)
    SMOKE_LENGTH = 128

    @staticmethod
    def setup(index, *, bind_device):
        if bind_device or index != 2:
            raise AssertionError('Must use the existing worker device')
        return {'missing_ops': []}

    class Model:
        def __init__(self, tokens, seed):
            self.value = tokens + seed

        def run(self):
            return {'out': self.value}


class NativeTests(unittest.TestCase):
    def test_config(self):
        names = sorted(MODELS)
        config = burn.config_for(names, None, None, 60, False)
        self.assertEqual(config['group']['models'], list(range(1, len(names) + 1)))
        self.assertEqual(config['cases'][names[0]]['lengths'], [128, 512, 2048, 4096])
        self.assertEqual(config['cases'][names[0]]['seeds'], [2123, 2124])
        for models, lengths in [([], None), (names * 2, None), (names, [1])]:
            with self.assertRaises(ValueError):
                burn.config_for(models, lengths, None, 60, False)

    def simulate(self, failure=None, start=0):
        with tempfile.TemporaryDirectory() as output, contextlib.ExitStack() as stack:
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            stack.enter_context(patch.dict(MODELS, toy=Toy))
            stack.enter_context(patch.object(execution, 'nonfinite_keys', return_value=[]))
            stack.enter_context(patch.object(execution, 'mismatch_details', return_value={}))
            diffs = stack.enter_context(patch.object(execution, 'differences'))

            def compare(*_):
                if isinstance(failure, Exception):
                    raise failure
                return ['out'] if diffs.call_count == failure else []

            diffs.side_effect = compare
            config = burn.config_for(['toy'], [64, 128], [42], 60, True)
            ctx = SimpleNamespace(task_config=config['cases']['toy'], device=2,
                                  output=output, start_subcase_idx=start)

            def case_result(**kwargs):
                return SimpleNamespace(stop_required=False, recycle_required=False, **kwargs)

            types = SimpleNamespace(CaseResult=case_result, SubcaseResult=SimpleNamespace,
                                    ErrorRecord=SimpleNamespace)
            result = burn.run_task('toy', ctx, types, Mock())
            summary = json.loads(next(Path(output).rglob('summary.json')).read_text())
            return result, summary

    def test_resume_and_device(self):
        result, summary = self.simulate(start=1)
        sub, = result.subcase_results
        self.assertEqual((sub.subcase_idx, sub.run_count, sub.error_count), (1, 3, 0))
        self.assertEqual(sub.subcase_param['shape'], [1, 128])
        self.assertEqual(summary['status'], 'PASS')

    def test_sdc_maps_to_one_record(self):
        result, summary = self.simulate(failure=6)
        first, second = result.subcase_results
        err, = first.error_records
        self.assertEqual((err.error_type, err.step, second.error_count), ('SDC', 1, 0))
        self.assertEqual(json.loads(err.error_info)['keys'], ['out'])
        self.assertEqual((summary['status'], summary['errors']), ('MISMATCH', 1))

    def test_reference_is_not_counted_as_sdc(self):
        result, summary = self.simulate(failure=1)
        self.assertTrue(result.stop_required)
        self.assertEqual(result.subcase_results[0].error_records[0].error_type, 'UnstableReference')
        self.assertEqual(summary['status'], 'UNSTABLE_REFERENCE')

    def test_native_error_policy(self):
        result, _ = self.simulate(RuntimeError('device'))
        self.assertTrue(result.recycle_required)
        self.assertEqual(result.next_subcase_idx, 1)
        result, _ = self.simulate(TimeoutError('timeout'))
        self.assertTrue(result.stop_required)
        self.assertFalse(result.recycle_required)
        self.assertEqual(result.subcase_results[0].error_records[0].error_type, 'Timeout')
