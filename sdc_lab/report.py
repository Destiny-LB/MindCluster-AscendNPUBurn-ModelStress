"""Write progress incrementally and keep one summary for each invocation."""
import datetime
import json
from pathlib import Path


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


class Report:
    def __init__(self, args, keys):
        self.args = args
        self.dir = Path(args.output).resolve() / ('%s_npu%d_' % (args.model, args.device) +
                   datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
        self.dir.mkdir(parents=True)
        print('Report:', self.dir, flush=True)
        self.info = dict(model=args.model, start=now(), args={k: v for k, v in vars(args).items() if k != 'plan'}, steps=0, errors=0,
                         measured_s=0., cases=0, status='RUNNING', checkpoints=keys)
        plan = [job.describe() for job in args.plan]
        (self.dir / 'plan.json').write_text(json.dumps(plan, indent=2), encoding='utf-8')
        self.info['planned_cases'] = len(plan)
        self.info['by_model'] = {
            name: dict(cases=0, steps=0, errors=0, measured_s=0.) for name in args.models}
        self.context = {}
        self.save()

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
