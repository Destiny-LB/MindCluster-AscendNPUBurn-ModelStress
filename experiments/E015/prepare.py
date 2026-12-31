"""Export E015 with the same pinned Block runner as E013."""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from experiments.E013.prepare import prepare as export


def prepare(dest):
    export(dest, HERE)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dest', type=Path)
    prepare(parser.parse_args().dest.resolve())
