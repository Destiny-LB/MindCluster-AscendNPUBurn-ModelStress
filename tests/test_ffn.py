"""Dense FFN case selection, precision, and per-projection evidence."""
import contextlib
import io
import unittest
from unittest.mock import MagicMock, patch

from sdc_lab import cases, execution, offline, runner
from sdc_lab.models import _dense_ffn as ffn
from sdc_lab.report import counters

DENSE = 'simplified_dense'


class FFNTests(unittest.TestCase):
    def test_baseline_and_replay(self):
        plan = runner.parse(['--model', 'all', '--suite', 'baseline']).plan
        jobs = [j for j in plan if j.case.params.get('path') == 'ffn']
        self.assertEqual([plan.index(j) + 1 for j in jobs], [4, 10, 16])
        self.assertEqual({j.case.params['precision'] for j in jobs}, set(ffn.DTYPES))
        for j in jobs:
            flags = ['--model', DENSE, '--seq-length', str(j.case.tokens), '--seed', str(j.case.seed)]
            for k, v in j.case.params.items():
                flags.extend(['--' + k, str(v)])
            replay, = runner.parse(flags).plan
            self.assertEqual(offline.identity(j.describe()), offline.identity(replay.describe()))

    def test_invalid_combinations(self):
        for flags in (['--model', DENSE, '--window', '32'],
                      ['--model', 'simplified_ds', '--path', 'ffn'],
                      ['--model', DENSE, '--path', 'ffn', '--attention', 'mha'],
                      ['--model', DENSE, '--path', 'ffn', '--precision', 'fp32',
                       '--seq-length', '4096', '--hidden', '8192', '--window', '64']):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                runner.parse(flags)

    def test_setup(self):
        with patch.object(ffn, 'init_npu', return_value=(None, None, 'npu:0', None, {'ok': True})):
            self.assertEqual(ffn.setup(0), {'ok': True})

    def test_windows_and_details(self):
        try:
            import torch
        except ImportError:
            self.skipTest('CPU torch unavailable')
        from sdc_lab.compare import window_differences, mismatch_details
        for precision in ffn.DTYPES:
            with self.subTest(precision=precision), patch.dict(vars(ffn), torch=torch, device='cpu'):
                m = ffn.Model(8, 23, path='ffn', hidden=16, window=8, precision=precision, profile='unit')
                ref = m.run()
                rows = list(m.run_window())
                self.assertEqual(window_differences(ffn, ref, rows), [[]] * 8)
                for i, key in zip((0, 3, 7), ffn.KEYS):
                    a = rows[i][key]
                    dtype = torch.int32 if a.element_size() == 4 else torch.int16
                    a.view(dtype)[1, 1] ^= 1
                    d = mismatch_details(ffn, key, ref[key], a)
                    self.assertEqual((d['count'], d['first']['index']), (1, [1, 1]))
                    self.assertEqual(int(d['first']['xor'], 16), 1)
                self.assertEqual(window_differences(ffn, ref, rows),
                                 [['gate_up'], [], [], ['swiglu'], [], [], [], ['out']])

    def test_batch_boundaries_and_short_window(self):
        model = MagicMock()
        rows = [{'out': i} for i in range(16)]
        def check(spec, ref, batch):
            return [['out'] if r['out'] in (7, 8, 15) else [] for r in batch]
        with patch.object(execution, 'window_differences', side_effect=check):
            model.run_window.return_value = iter(rows)
            observed = list(execution.checked_window(ffn, model, {}, 16))
            self.assertEqual([r['out'] for r, hits, _ in observed if hits], [7, 8, 15])
            self.assertEqual([r['out'] for r, _, end in observed if end], [15])
            for window in (15, 17):
                model.run_window.return_value = iter(rows)
                with self.assertRaises(RuntimeError):
                    list(execution.checked_window(ffn, model, {}, window))

    def test_window_accounting(self):
        report = MagicMock(info=dict(counters(), by_model={DENSE: counters()}), digests=None,
                           context={'model': DENSE})
        case = cases.ModelCase(8, 1, {'window': 8})
        model = MagicMock()
        model.run_window.side_effect = lambda: [{'out': i} for i in range(8)]
        hits = [[], [], ['out'], ['out'], [], [], [], ['out']]
        with patch.object(ffn, 'Model', return_value=model), \
                patch.object(execution, 'establish_reference', return_value=({'out': 0}, 'AB')), \
                patch.object(execution, 'window_differences', return_value=hits), \
                patch.object(execution, 'mismatch_details', return_value={}) as detail:
            execution.run_case(ffn, case, report, seconds=1, smoke=True)
            detail.assert_called_once_with(ffn, 'out', 0, 2)
        end = report.event.call_args.kwargs
        self.assertEqual((end['case_steps'], end['case_errors'], end['max_error_streak']), (24, 9, 2))
        self.assertEqual(end['checkpoint_errors'], {'out': 9})
        self.assertEqual(report.count_error.call_count, 9)
