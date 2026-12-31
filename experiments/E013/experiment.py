"""E013. Run only in the standalone directory produced by prepare.py."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
META = HERE / 'E013.json'
SECONDS = 30
LIMIT = {'smoke': 180, 'formal': 1080}
# One-based positions in the pinned all-model rotation and baseline.
INCREMENT = [(3, 31), (3, 59), (1, 52), (2, 19), (1, 49), (2, 48),
             (3, 11), (2, 12), (3, 23), (3, 24)]
# Each path retains one baseline shape, dtype, profile and seed. Vary window order.
SWEEPS = [(4, (1, 8, 16, 32, 64)), (12, (64, 32, 16, 8, 1)),
          (14, (16, 64, 8, 32, 1)), (23, (1, 32, 8, 64, 16))]


def write(path, value):
    with path.open('x', encoding='utf-8') as f:
        json.dump(value, f, indent=2)


def build(commit, block):
    from sdc_lab import runner
    from sdc_lab.cases import LIBRARY
    if LIBRARY.resolve() != HERE / 'cases' or META.exists():
        raise ValueError('Use a fresh, isolated export')

    def plan(name):
        return [j.describe() for j in runner.parse(['--model', 'all', '--suite', name]).plan]

    baseline, rotation = plan('baseline'), plan('rotation')

    def config(j):
        return {k: v for k, v in j.items() if k not in ('round', 'slot')}

    def params(j):
        return {k: v for k, v in config(j).items() if k != 'model'}

    inc = [rotation[(r-1)*60+i-1] for r, i in INCREMENT]
    win = [dict(baseline[i-1], window=w) for i, sizes in SWEEPS for w in sizes]
    if len(baseline) != 54 or len(rotation) != 180 or any(
            config(j) in map(config, baseline) for j in inc):
        raise ValueError('Unexpected source plans')
    # Reuse rotation parsing and validation in the export only. Round 1 = I, round 2 = W.
    for model in runner.MODELS:
        rounds = [[params(j) for j in part if j['model'] == model] for part in (inc, win)]
        (LIBRARY / model / 'rotation.json').write_text(
            json.dumps(dict(model=model, suite='rotation', rounds=rounds), indent=2), encoding='utf-8')
    jobs = plan('rotation')
    if len(jobs) != 30 or list(map(config, jobs[:10])) != list(map(config, inc)):
        raise ValueError('Unexpected interleaving')
    smoke_steps = sum(3 * j.get('window', 1) for j in jobs)
    write(META, dict(commit=commit, block=block, plan=jobs, smoke_steps=smoke_steps,
                     seconds=SECONDS, limits=LIMIT))
    print('E013', len(jobs), 'cases, smoke steps', smoke_steps, 'formal seconds', SECONDS*len(jobs))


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
    if jobs != meta['plan'] or len(jobs) != 30 or SECONDS != meta['seconds']:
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
