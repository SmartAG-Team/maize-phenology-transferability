"""Sensitivity using model/transformer/ and inputs from data/."""
from simulation.common.sensitivity import simulate as _simulate, run as _run, main as _main

FAMILY = 'thermal_transformer'


def simulate(*args, **kwargs):
    return _simulate(FAMILY, *args, **kwargs)


def run(*args, **kwargs):
    return _run(FAMILY, *args, **kwargs)


def main():
    _main(FAMILY)


if __name__ == '__main__':
    main()
