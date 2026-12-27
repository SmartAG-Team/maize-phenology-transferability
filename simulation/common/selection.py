"""simulation common selection implementation."""
from __future__ import annotations

import numpy as np
import torch
from model.prediction import _predict_artifact
from simulation.common.objectives import _link_probability, range_nll
from simulation.common.observations import _weights


def _finite_date_mae(dates, prediction, weight):
    valid = np.isfinite(prediction)
    error = abs(prediction - dates.observed.to_numpy())
    if '_source_mass' not in dates:
        return float(np.dot(weight[valid], error[valid]) / weight[valid].sum()) if valid.any() else None
    value, mass = 0., 0.
    for source in dates.source.unique():
        rows = dates.source.eq(source).to_numpy()
        selected = rows & valid
        if not selected.any():
            return None
        declared = float(dates.loc[rows, '_source_mass'].iloc[0])
        value += declared * np.dot(weight[selected], error[selected]) / weight[selected].sum()
        mass += declared
    return float(value / mass)


def _selection(artifact, link, cache, dates, visits, joint_weight):
    ids = np.unique(np.r_[dates.u.to_numpy(int), visits.u.to_numpy(int)])
    if not len(ids):
        return (0., 0.), dict(date_mae=None, visit_nll=None, invalid_fraction=0., labels=0)
    values = _predict_artifact(artifact, cache['raw'], cache['lengths'], cache['context'], cache['units'], ids)
    lookup = {u: i for i, u in enumerate(ids)}
    loss, missing, count = 0., 0, 0
    result = dict(date_mae=None, visit_nll=None)
    if len(dates):
        prediction = values[dates.u.map(lookup).to_numpy(), dates['head'].to_numpy(int)]
        valid = np.isfinite(prediction)
        weight = _weights(dates)
        mae = _finite_date_mae(dates, prediction, weight)
        result['date_mae'] = mae
        loss += (mae / 10) if mae is not None else 1e6
        missing += int((~valid).sum())
        count += len(dates)
    if len(visits) and joint_weight > 0:
        p = values[visits.u.map(lookup).to_numpy()]
        valid = ~np.isinf(p).any(1)
        p = np.nan_to_num(p, nan=10000.)
        if valid.any():
            vv = visits.loc[valid]
            with torch.no_grad():
                probabilities = _link_probability(link, p[valid], vv)
                error = range_nll(probabilities, vv._lo.to_numpy(), vv._hi.to_numpy()).cpu().numpy()
            weight = _weights(visits, True)[valid]
            nll = float(np.dot(weight, error) / weight.sum())
        else:
            nll = None
        result['visit_nll'] = nll
        loss += joint_weight * (nll if nll is not None else 1e6)
        missing += int((~valid).sum())
        count += len(visits)
    result.update(invalid_fraction=missing / max(count, 1), labels=count, combined_selection_loss=float(loss))
    # No artificial day penalty: availability is the first selection criterion.
    return (result['invalid_fraction'], loss), result


def _candidates(steps):
    return sorted(set([0, steps] + [value for value in [80, 160, 320, 640, 1280, 2560] if value <= steps]))


def should_extend_budget(history, selected_steps, budget):
    """Continue a maximum-budget winner only for continuing source-only gain."""
    if budget < 80 or budget >= 2560 or selected_steps != budget:
        return False
    scored = [row for row in history if 'combined_selection_loss' in row
              and np.isfinite(row['combined_selection_loss'])]
    last = next((row for row in reversed(scored) if row['step'] == budget), None)
    smaller = [row for row in scored if row['step'] < budget]
    if last is None or not smaller:
        return False
    best = min(smaller, key=lambda row: (row['invalid_fraction'], row['combined_selection_loss'], row['step']))
    same_availability = abs(last['invalid_fraction'] - best['invalid_fraction']) <= 1e-12
    improved_availability = last['invalid_fraction'] < best['invalid_fraction'] - 1e-12
    return bool(improved_availability or
        (same_availability and best['combined_selection_loss'] - last['combined_selection_loss'] > .001))


def _extended_selection(runner, steps, family):
    budget, extensions = int(steps), []
    while True:
        result = runner(budget)
        selected, history = result[2], result[3]
        if not should_extend_budget(history, selected, budget):
            return result, extensions, budget
        following = min(2 * budget, 2560)
        last = next(row for row in reversed(history) if row['step'] == budget)
        extensions.append(dict(from_updates=budget, to_updates=following,
            source_validation_loss=last['combined_selection_loss'], invalid_fraction=last['invalid_fraction'],
            reason='maximum-budget winner improved validation availability, or reduced loss by >0.001 at unchanged availability'))
        print(f'joint_fit {family} source-only budget extension {budget}->{following}', flush=True)
        budget = following
