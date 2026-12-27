"""simulation common teachers implementation."""
from __future__ import annotations

import numpy as np
from model.common.schema import N_STAGES
from model.prediction import _predict_artifact
from simulation.beta_thermal.calibration import _select_beta
from simulation.common.observations import _effective_ids
from simulation.common.thermal import _thermal_fit


def _teachers(cache, dates, visits, joint_weight, steps, seed):
    """Nested group cross-fitting: held responses never select beta curvature or updates.

    Each of three teacher folds reserves 20% of its remaining complete source
    groups for its own beta-curvature/update selection, then refits all remaining source
    groups. The supplied budget is the declared budget, never a budget selected
    using this teacher's held responses. One remaining group cannot support
    validation; that case uses the predeclared curvature 1. and fixed budget.
    """
    ids = _effective_ids(dates, visits, joint_weight)
    u = cache['units'].set_index('u')
    blocks = sorted(u.loc[ids, 'block'].astype(str).unique())
    prediction = np.full((len(cache['raw']), N_STAGES), np.nan)
    receipts = []
    if len(blocks) < 2:
        return prediction, [dict(fit_blocks=[], held_blocks=blocks, status='no_excluded_block_teacher_possible')]
    rng = np.random.default_rng(seed)
    rng.shuffle(blocks)
    assignment = {block: i % min(3, len(blocks)) for i, block in enumerate(blocks)}
    for group in sorted(set(assignment.values())):
        held = ids[u.loc[ids, 'block'].astype(str).map(assignment).to_numpy() == group]
        train = np.setdiff1d(ids, held)
        dd, vv = dates[dates.u.isin(train)], visits[visits.u.isin(train)]
        remaining = np.array(sorted(u.loc[train, 'block'].astype(str).unique()), dtype=object)
        np.random.default_rng(seed + 1000 + group).shuffle(remaining)
        tune_blocks = set(remaining[:max(1, int(np.ceil(.2 * len(remaining))))]) if len(remaining) > 1 else set()
        tuning = train[u.loc[train, 'block'].astype(str).isin(tune_blocks).to_numpy()]
        fitting = np.setdiff1d(train, tuning)
        if len(tuning):
            selection_d, selection_v = dd[dd.u.isin(fitting)], vv[vv.u.isin(fitting)]
            tune_d, tune_v = dd[dd.u.isin(tuning)], vv[vv.u.isin(tuning)]
            selected, _, count, trials = _select_beta(cache, selection_d, selection_v,
                joint_weight, steps, seed + group, (tune_d, tune_v))
            curvature, selection_status = selected['curvature'], 'nested_source_validation'
        else:
            curvature, count, trials = 1., int(steps), []
            selection_status = 'single_remaining_group_predeclared_curvature_and_budget'
        model, _, _, _ = _thermal_fit(cache, dd, vv, 'beta', curvature, joint_weight, count, seed + group, fixed=True)
        model['baseline_family'] = 'nonlinear_T'
        prediction[held] = _predict_artifact(model, cache['raw'], cache['lengths'], cache['context'], cache['units'], held, extensions=True)
        receipts.append(dict(fit_blocks=sorted(u.loc[train, 'block'].astype(str).unique()),
            held_blocks=sorted(u.loc[held, 'block'].astype(str).unique()), fit_units=train.tolist(), held_units=held.tolist(),
            selection_fit_units=fitting.tolist(), selection_tune_units=tuning.tolist(),
            selection_fit_blocks=sorted(u.loc[fitting, 'block'].astype(str).unique()),
            selection_tune_blocks=sorted(tune_blocks), response='beta', curvature=float(curvature), selected_steps=int(count),
            selection_candidates=trials, declared_max_updates=int(steps), selection_status=selection_status,
            baseline_family='nonlinear_T', status='excluded_block'))
    return prediction, receipts


def _teacher_curvatures(n, receipts):
    curvature = np.ones(n, dtype=float)
    for row in receipts:
        if row.get('status') == 'excluded_block':
            curvature[np.asarray(row['held_units'], int)] = row['curvature']
    return curvature
