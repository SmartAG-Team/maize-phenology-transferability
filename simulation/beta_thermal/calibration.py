"""simulation beta_thermal calibration implementation."""
from __future__ import annotations

from model.common.observation import OrderedStageLink
from model.common.reference import BETA_CURVATURE_GRID
from model.common.state import _load_state
from simulation.common.selection import _selection
from simulation.common.thermal import _thermal_fit


def _select_beta(cache, dates, visits, joint_weight, steps, seed, tune):
    """Select beta curvature and updates using only the explicitly supplied source rows."""
    trials, chosen = [], None
    for curvature in BETA_CURVATURE_GRID:
        model, state, count, history = _thermal_fit(cache, dates, visits, 'beta', curvature,
            joint_weight, steps, seed, tune)
        key, score = (_selection(model, _load_state(OrderedStageLink(), state), cache,
            *tune, joint_weight) if tune is not None else ((0., 0.), {}))
        trials.append(dict(response='beta', curvature=curvature, selected_steps=count, candidates=history, **score))
        if chosen is None or key < chosen[0]:
            model['baseline_family'] = 'nonlinear_T'
            chosen = key, model, state, count
    return chosen[1], chosen[2], chosen[3], trials


def calibrate(cache, dates, assessments, *, curvature=None, joint_weight=.25, steps=320, seed=17, tune=None, fixed=False):
    if curvature is None:
        if fixed:
            raise ValueError('A fixed beta refit requires the selected curvature')
        return _select_beta(cache, dates, assessments, joint_weight, steps, seed, tune)
    return _thermal_fit(cache, dates, assessments, 'beta', curvature, joint_weight, steps, seed, tune, fixed)


FAMILY = 'nonlinear_T'


def run(**kwargs):
    """Calibrate this model and its required baseline on a declared data split."""
    from simulation.common.workflows import calibration
    return calibration(FAMILY, **kwargs)


def main():
    from simulation.common.workflows import main as workflow_main
    workflow_main(FAMILY, 'calibration')


if __name__ == '__main__':
    main()
