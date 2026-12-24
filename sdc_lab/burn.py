"""Optional adapter. Only the native launcher imports Ascend NPU-Burn."""
import json
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

from .cases import dimensions, expand
from .execution import prepare, run_case
from .models import MODELS
from .report import Report, now


def config_for(models, lengths, seeds, seconds, smoke):
    if not models or len(set(models)) != len(models) or seconds <= 0:
        raise ValueError('Specify distinct models and positive case duration')
    cases = {}
    for seq, name in enumerate(models, 1):
        sizes, inputs = dimensions(MODELS[name], lengths, seeds, smoke=smoke)
        cases[name] = dict(seq=seq, lengths=sizes, seeds=inputs,
                           case_duration=seconds, smoke=smoke)
    return {'cases': cases, 'group': {'models': list(range(1, len(cases) + 1))}}


class NativeEvents:
    """Stream detailed evidence to JSONL, returning one native error per bad iteration."""

    def __init__(self, name, device, logger, record_type):
        self.name, self.device = name, device
        self.logger, self.record_type = logger, record_type
        self.errors = []

    def __call__(self, row):
        kind = row['kind']
        error_type = {'MISMATCH': 'SDC', 'REFERENCE_MISMATCH': 'UnstableReference',
                      'NONFINITE_REFERENCE': 'NonFiniteReference',
                      'RUNTIME_ERROR': 'RuntimeError', 'TIMEOUT': 'Timeout'}.get(kind)
        log = self.logger.error if error_type else self.logger.info
        log('[%s] NPU:%s %s', self.name, self.device, json.dumps(row))
        if error_type:
            self.errors.append(self.record_type(
                op_name=self.name, detect_type='sdc', step=row.get('case_step', -1),
                timestamp=row['time'], error_type=error_type,
                error_info=json.dumps(row, ensure_ascii=False)))


def run_task(name, ctx, entities, logger):
    """Called by Scheduler in the worker that owns ctx.device."""
    cfg = ctx.task_config
    spec = MODELS[name]
    plan = expand(spec, cfg['lengths'], cfg['seeds'])
    args = SimpleNamespace(model=name, device=ctx.device, output=str(Path(ctx.output) / 'models'),
                           backend='npu-burn', **cfg)
    if ctx.start_subcase_idx == len(plan):
        return entities.CaseResult(subcase_results=[], next_subcase_idx=len(plan))
    if not 0 <= ctx.start_subcase_idx < len(plan):
        raise ValueError('Invalid resume index')
    events = NativeEvents(name, ctx.device, logger, entities.ErrorRecord)
    report = Report(args, spec.KEYS, on_event=events)
    outcome = entities.CaseResult(subcase_results=[], next_subcase_idx=len(plan))
    status = 'PASS'
    for idx in range(ctx.start_subcase_idx, len(plan)):
        case = plan[idx]
        events.errors = []
        report.context = dict(tokens=case.tokens, seed=case.seed, case=idx + 1)
        steps, measured = report.info['steps'], report.info['measured_s']
        start = time.monotonic()
        try:
            if idx == ctx.start_subcase_idx:
                prepare(spec, ctx.device, report, bind_device=False)
            stop = run_case(spec, case, report, seconds=cfg['case_duration'],
                            smoke=cfg['smoke'], case_number=idx + 1)
            if stop:
                status = stop
                outcome.next_subcase_idx = idx + 1
                outcome.stop_required = True
        except Exception as exc:
            status = 'TIMEOUT' if isinstance(exc, TimeoutError) else 'RUNTIME_ERROR'
            (report.dir / 'error.log').write_text(traceback.format_exc(), encoding='utf-8')
            report.event(status, error=str(exc))
            outcome.next_subcase_idx = idx + 1
            outcome.stop_required = status == 'TIMEOUT'
            outcome.recycle_required = not outcome.stop_required
        outcome.subcase_results.append(entities.SubcaseResult(
            subcase_idx=idx, subcase_name=name, op_names=[name], subcase_param=case.params(),
            run_count=report.info['steps'] - steps, exec_time=time.monotonic() - start,
            compute_time=report.info['measured_s'] - measured, stream_count=1,
            error_count=len(events.errors), error_records=events.errors))
        if outcome.stop_required or outcome.recycle_required:
            break
    if status == 'PASS' and report.info['errors']:
        status = 'MISMATCH'
    report.info.update(status=status, end=now())
    report.event('END', status=status, errors=report.info['errors'])
    return outcome


def register_models():
    """OpBase.__init_subclass__ registers each named class in the native OpFactory."""
    from benchmarks.op.op_base import OpBase, OpFactory
    from common.log import logger
    from entity import context

    class ModelTask(OpBase):
        def case_run(self):
            return run_task(self.model_name, self.task_ctx, context, logger)

    for name in MODELS:
        class_name = ''.join(word.capitalize() for word in name.split('_')) + 'Op'
        key = class_name.lower()
        if key in OpFactory._op_registry:
            raise ValueError('Duplicate NPU-Burn task: ' + name)
        type(class_name, (ModelTask,), {'model_name': name})
