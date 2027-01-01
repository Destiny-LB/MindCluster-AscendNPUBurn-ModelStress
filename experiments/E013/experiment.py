"""Run only in the standalone directory produced by prepare.py."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import design
from design import NAME, configure

HERE = Path(__file__).resolve().parent
META = HERE / f'{NAME}.json'
SECONDS = 30
LIMIT = getattr(design, 'LIMIT', {'smoke': 180, 'formal': 1080})


def write(path, value):
    with path.open('x', encoding='utf-8') as f:
        json.dump(value, f, indent=2)


def build(commit, block):
    from sdc_lab.cases import LIBRARY
    if LIBRARY.resolve() != HERE / 'cases' or META.exists():
        raise ValueError('Use a fresh, isolated export')

    jobs = configure()
    smoke_steps = sum(3 * j.get('window', 1) for j in jobs)
    write(META, dict(commit=commit, block=block, plan=jobs, smoke_steps=smoke_steps,
                     seconds=SECONDS, limits=LIMIT))
    print(NAME, len(jobs), 'cases, smoke steps', smoke_steps, 'formal seconds', SECONDS*len(jobs))


def run(args):
    from sdc_lab import runner
    meta = json.loads(META.read_bytes())
    flags = ['--model', 'all', '--suite', 'rotation', '--device', str(args.device),
             '--label', args.label, '--case-duration', str(SECONDS), '--output', str(args.output)]
    if args.role == 'ref':
        flags.append('--stop-on-error')
    if args.phase == 'smoke':
        flags.append('--smoke')
    jobs = [j.describe() for j in runner.parse(flags).plan]
    if jobs != meta['plan'] or len(jobs) != getattr(design, 'CASE_COUNT', 30) or SECONDS != meta['seconds']:
        raise ValueError('Unexpected plan')
    args.output.mkdir(parents=True)
    write(args.output / 'run.json', dict(commit=meta['commit'], role=args.role, phase=args.phase,
                                        label=args.label, device=args.device))
    command = [sys.executable, '-B', '-u', str(HERE / 'main.py')] + flags
    with (args.output / 'run.log').open('xb') as log:
        try:
            code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                  timeout=LIMIT[args.phase]).returncode
        except subprocess.TimeoutExpired:
            code = 124
    write(args.output / 'exit.json', code)
    print(args.label, args.phase, 'exit', code, args.output)
    return code


if __name__ == '__main__':
    if sys.argv[1:2] == ['prepare']:
        build(*sys.argv[2:])
    else:
        p = argparse.ArgumentParser(description=__doc__)
        p.add_argument('--phase', choices=LIMIT, required=True)
        p.add_argument('--role', choices=('ref', 'target'), required=True)
        p.add_argument('--label', required=True)
        p.add_argument('--device', required=True, type=int)
        p.add_argument('--output', required=True, type=Path)
        sys.exit(run(p.parse_args()))
