"""Climate change using model/transformer/ and inputs from data/."""
from simulation.common.climate import simulate_year as _simulate, run as _run, main as _main

FAMILY = 'thermal_transformer'


def simulate_year(*args, **kwargs):
    return _simulate(FAMILY, *args, **kwargs)


def run(*args, **kwargs):
    return _run(FAMILY, *args, **kwargs)


def main():
    _main(FAMILY)


if __name__ == '__main__':
    main()
