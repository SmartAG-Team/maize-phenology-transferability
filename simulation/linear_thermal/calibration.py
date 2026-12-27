"""Direct joint calibration of linear-thermal stage thresholds."""
from simulation.common.thermal import _thermal_fit


def calibrate(cache, dates, assessments, *, joint_weight=.25, steps=320, seed=17, tune=None, fixed=False):
    return _thermal_fit(cache, dates, assessments, 'linear', 1., joint_weight, steps, seed, tune, fixed)


FAMILY = 'T'


def run(**kwargs):
    """Calibrate this model and its required baseline on a declared data split."""
    from simulation.common.workflows import calibration
    return calibration(FAMILY, **kwargs)


def main():
    from simulation.common.workflows import main as workflow_main
    workflow_main(FAMILY, 'calibration')


if __name__ == '__main__':
    main()
