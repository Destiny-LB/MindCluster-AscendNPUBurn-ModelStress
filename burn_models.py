"""Run model tasks in the original Ascend NPU-Burn CLI and spawn workers."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import time

from sdc_lab.burn import config_for, register_models
from sdc_lab.models import MODELS


def native_main():
    # npu_burn.py imports sibling packages by their top-level names.
    import npu_burn
    register_models()
    return npu_burn.main


def wait_for_reports(out, timeout):
    # The upstream report process is detached. Do not let a container exit before it
    # has written the results and the final timing CSV.
    report = out / 'output' / 'report'
    paths = [report / ('npu_burn_' + suffix + '.csv') for suffix in ('results', 'timing')]
    deadline = time.monotonic() + timeout
    while True:
        if all(p.is_file() and p.stat().st_size for p in paths):
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(.2)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--burn-root', type=Path, help='Directory containing the built npu_burn.py')
    p.add_argument('--device', '-d', required=True, help='NPU-Burn device list, e.g. 0 or 0,1')
    p.add_argument('--model', nargs='+', choices=sorted(MODELS), required=True)
    p.add_argument('--seq-length', type=int, nargs='+')
    p.add_argument('--seed', type=int, nargs='+')
    p.add_argument('--case-duration', type=int, default=60, help='Seconds per shape and seed')
    p.add_argument('--smoke', action='store_true', help='Three measured steps per subcase')
    p.add_argument('--output', type=Path, default=Path('results'))
    p.add_argument('--cpu-affinity', action='store_true')
    p.add_argument('--log-level', choices=['info', 'debug', 'warning', 'error'], default='info')
    args = p.parse_args()
    try:
        config = config_for(args.model, args.seq_length, args.seed, args.case_duration, args.smoke)
    except ValueError as exc:
        p.error(str(exc))
    root = args.burn_root
    if root is None:
        spec = importlib.util.find_spec('ascend_npu_burn')
        if not spec or not spec.submodule_search_locations:
            p.error('Install Ascend NPU-Burn or specify --burn-root. Standalone: python main.py')
        root = Path(next(iter(spec.submodule_search_locations)))
    root = root.resolve()
    if not (root / 'npu_burn.py').is_file():
        p.error('Missing npu_burn.py under ' + str(root))
    # Each invocation owns its report tree. Upstream cleans CSV files on startup.
    args.output.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix='burn-', dir=args.output.resolve()))
    path = out / 'model_cases.json'
    path.write_text(json.dumps(config, indent=2), encoding='utf-8')
    print('NPU-Burn output:', out, flush=True)
    for chip in ('A3', 'A5'):
        os.environ['NPU_BURN_' + chip + '_CONFIG'] = str(path)
    sys.path.insert(0, str(root))
    sys.argv = ['npu_burn.py', '-d', args.device, '-g', 'models', '--output', str(out),
                '--log_level', args.log_level]
    if args.cpu_affinity:
        sys.argv.append('--cpu_affinity')
    launch = native_main()
    from common.const import REPORT_TIMEOUT_S
    try:
        launch()
    except SystemExit as exit_status:
        if exit_status.code in (0, 2) or (out / 'models').is_dir():
            if not wait_for_reports(out, REPORT_TIMEOUT_S):
                print('Missing NPU-Burn CSV report under ' + str(out), file=sys.stderr)
                if exit_status.code == 0:
                    raise SystemExit(1) from exit_status
        raise


if __name__ == '__main__':
    main()
elif __name__ == '__mp_main__':
    # spawn re-executes the entry file with the parent's sys.path and environment.
    native_main()
