"""Independent MAE and bias evaluation for model/transformer/."""
from simulation.common.validation import validate as _validate
from simulation.common.workflows import validation as _run, main as _main

FAMILY = 'thermal_transformer'


def validate(artifact, raw, lengths, context, units, ids, labels):
    return _validate(FAMILY, artifact, raw, lengths, context, units, ids, labels)


def run(**kwargs):
    return _run(FAMILY, **kwargs)


def main():
    _main(FAMILY, 'validation')


if __name__ == '__main__':
    main()
