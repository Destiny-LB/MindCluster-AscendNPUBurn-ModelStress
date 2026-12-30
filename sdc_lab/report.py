"""Write progress incrementally and keep one summary for each invocation."""
import datetime
import json
import uuid
from pathlib import Path


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def counters():
    return dict(cases=0, steps=0, errors=0, measured_s=0., reference_errors=0,
                skipped_cases=0, total_errors=0)


class Report:
    def __init__(self, args, keys):
        self.args = args
        prefix = args.models[0] if len(args.models) == 1 else 'multi'
        self.dir = Path(args.output).resolve() / ('%s_npu%d_' % (prefix, args.device) +
                   datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
        self.dir.mkdir(parents=True)
        print('Report:', self.dir, flush=True)
        self.digests = None
        self.info = dict(run_id=uuid.uuid4().hex, start=now(),
                         args={k: v for k, v in vars(args).items() if k != 'plan'},
                         **counters(), status='RUNNING', checkpoints=keys)
        plan = [job.describe() for job in args.plan]
        (self.dir / 'plan.json').write_text(json.dumps(plan, indent=2), encoding='utf-8')
        self.info['planned_cases'] = len(plan)
        self.info['by_model'] = {
            name: counters() for name in args.models}
        self.context = {}
        self.save()

    def count_error(self, *, reference=False):
        for stats in (self.info, self.info['by_model'][self.context['model']]):
            stats['reference_errors' if reference else 'errors'] += 1
            stats['total_errors'] += 1

    def save(self):
        temp = self.dir / 'summary.tmp'
        temp.write_text(json.dumps(self.info, indent=2), encoding='utf-8')
        temp.replace(self.dir / 'summary.json')

    def event(self, kind, **data):
        row = dict(time=now(), step=self.info['steps'], kind=kind, **self.context, **data)
        line = json.dumps(row)
        with (self.dir / 'events.jsonl').open('a', encoding='utf-8') as fp:
            print(line, file=fp)
        self.save()
        print(line, flush=True)
