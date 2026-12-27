"""Historical using model/transformer/ and inputs from data/."""
from simulation.common.workflows import simulate as _simulate, historical as _run, main as _main

FAMILY = 'thermal_transformer'


def simulate(*args, **kwargs):
    return _simulate(FAMILY, *args, **kwargs)


def run(*args, **kwargs):
    return _run(FAMILY, *args, **kwargs)


def main():
    _main(FAMILY, 'historical')


if __name__ == '__main__':
    main()
