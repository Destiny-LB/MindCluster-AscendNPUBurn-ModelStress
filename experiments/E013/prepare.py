"""Export the pinned Block runner into a fresh directory, without switching branches."""
import argparse
import io
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BLOCK = '53957b9d6daa6d3a3a9dc16e5c3689822f1c88cc'


def git(*args):
    return subprocess.check_output(['git', '-C', str(ROOT), *args])


def prepare(dest, design=HERE):
    if subprocess.call(['git', '-C', str(ROOT), 'cat-file', '-e', BLOCK + '^{commit}']):
        raise SystemExit('Missing Block source. Run git fetch origin block-stress first.')
    data = git('archive', '--format=zip', BLOCK, 'main.py', 'sdc_lab', 'cases')
    dest.mkdir(parents=True)
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        archive.extractall(dest)
    for name in ('experiment.py', 'report.py'):
        shutil.copyfile(HERE / name, dest / name)
    shutil.copyfile(design / 'design.py', dest / 'design.py')
    for module in ('patterns.py', 'replay.py', 'working_set.py'):
        if (design / module).is_file():
            shutil.copyfile(design / module, dest / 'sdc_lab/models' / module)
    commit = git('rev-parse', '--short=12', 'HEAD').decode().strip()
    if git('status', '--porcelain', '--', str(HERE), str(design)):
        commit += '-dirty'
    subprocess.run([sys.executable, '-B', 'experiment.py', 'prepare', commit, BLOCK],
                   cwd=dest, check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dest', type=Path)
    prepare(parser.parse_args().dest.resolve())
