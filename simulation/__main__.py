"""Run the current calibration experiments."""
import argparse
from pathlib import Path
from .runner import BASE, run

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=BASE)
    parser.add_argument('--case', nargs='+')
    parser.add_argument('--steps', type=int, default=320)
    args = parser.parse_args()
    run(args.output, args.case, args.steps)
