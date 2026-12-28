"""Synthetic one-pass reports, including a reference that cannot be established."""
import json
from pathlib import Path
import tempfile
import unittest
import uuid

import analyze
from sdc_lab import runner
from sdc_lab.models.projection import SPECS


def report(path, skip=(), recovered=(), errors=()):
    path.mkdir()
    spec = SPECS['ffn_block']
    plan = [j.describe() for j in runner.parse(['--suite', 'ffn_scaling']).plan]
    uid = uuid.uuid4().hex
    n = len(plan) - len(skip)
    refs = len(skip) + len(recovered)
    summary = dict(run_id=uid, status='UNSTABLE_REFERENCE' if skip else
                   'MISMATCH' if refs or errors else 'PASS',
                   args=dict(models=['ffn_block'], label=path.name, suite='ffn_scaling',
                             duration=None, smoke=True, case_duration=30),
                   cases=n, planned_cases=len(plan), steps=n*3, reference_errors=refs,
                   skipped_cases=len(skip), errors=len(errors), total_errors=refs+len(errors),
                   env=dict(device_name='npu', arch='arm', python='3', torch='t', torch_npu='n'),
                   digests=dict(cases=n, algorithm='sha256', driver='a', cann='b', models_sha256='a'*64))
    (path / 'summary.json').write_text(json.dumps(summary), encoding='utf-8')
    (path / 'plan.json').write_text(json.dumps(plan), encoding='utf-8')
    with (path / 'events.jsonl').open('w') as log, (path / 'digests.jsonl').open('w') as out:
        for i, job in enumerate(plan, 1):
            ctx = dict(job, cycle=1, case=i)
            def emit(kind, **kw):
                print(json.dumps(dict(ctx, kind=kind, **kw)), file=log)
            if i in skip or i in recovered:
                emit('REFERENCE_ARBITRATION', pair=None if i in skip else 'BC',
                     mismatches={'AB': ['dWgate_up'], 'AC': ['dWgate_up'],
                                 'BC': ['d_norm'] if i in skip else []})
                emit('DETAIL', pair='AB', differences=[dict(key='dWgate_up', count=2)])
            if i in skip:
                emit('CASE_SKIPPED')
                continue
            hit = i in errors
            keys = ['dx', 'd_norm']
            if hit:
                emit('MISMATCH', case_step=2, keys=keys)
            emit('CASE_DONE', case_steps=3, case_errors=int(hit),
                 error_signatures=[dict(keys=keys, count=1)] if hit else [])
            def tensor(code='a'):
                return dict(shape=[2], dtype='torch.float32', sha256=code*64)
            # A, D, G, O, P have three forward scales and three backward scales.
            fwd, bwd = 'abcac'[i-1], 'abcca'[i-1]
            row = dict(ctx, run_id=uid, pair='BC' if i in recovered else 'AB',
                       inputs={'x': tensor(), 'dy': tensor('aaabc'[i-1]),
                               'weight.Wdown': tensor(fwd), 'weight.Wgate_up': tensor()},
                       outputs={k: tensor(fwd if k in spec.forward else bwd) for k in spec.KEYS})
            print(json.dumps(row), file=out)
    return path


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.ref = report(Path(tmp.name) / 'ref')
        self.test = Path(tmp.name) / 'target'

    def test_pass_and_control_mismatch(self):
        data = analyze.analyze(self.ref, report(self.test))
        self.assertEqual(data['comparison']['compared_cases'], 5)
        self.assertFalse(any(data['control_differences'].values()))
        path = self.ref / 'digests.jsonl'
        rows = list(map(json.loads, path.read_text().splitlines()))
        rows[3]['outputs']['down']['sha256'] = 'b'*64
        path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
        data = analyze.analyze(self.ref, self.test)
        self.assertEqual(data['control_differences']['AO'], ['down'])
        self.assertEqual(data['comparison']['status'], 'MISMATCH')

    def test_recovered_skipped_and_measured(self):
        data = analyze.analyze(self.ref, report(self.test, skip=[3], recovered=[2], errors=[4]))
        rows = data['target']['rows']
        self.assertEqual(rows[1]['pair'], 'BC')
        self.assertIsNone(rows[2]['rate'])
        self.assertEqual(rows[3]['rate'], 1/3)
        self.assertEqual(rows[3]['first_step'], 2)
        self.assertEqual(data['comparison']['compared_cases'], 0)
        text = analyze.markdown(data)
        for expected in ['INCONCLUSIVE', '跳过', '仲裁 BC', 'G/O', '1/3', 'dWgate_up × 2']:
            self.assertIn(expected, text)

    def test_guards(self):
        with self.assertRaises(ValueError):
            analyze.analyze(self.ref, self.ref)
        report(self.test, errors=[1])
        with self.assertRaises(ValueError):
            analyze.analyze(self.test, self.ref)
        path = self.test / 'events.jsonl'
        path.write_text('')
        with self.assertRaises(ValueError):
            analyze.analyze(self.ref, self.test)

    def test_all_skipped_and_stage_mismatch(self):
        report(self.test, skip=[1, 2, 3, 4, 5])
        data = analyze.analyze(self.ref, self.test)
        self.assertTrue(all(r['rate'] is None for r in data['target']['rows']))
        path = self.test / 'summary.json'
        info = json.loads(path.read_text())
        info['args']['smoke'] = False
        path.write_text(json.dumps(info))
        with self.assertRaises(ValueError):
            analyze.analyze(self.ref, self.test)
