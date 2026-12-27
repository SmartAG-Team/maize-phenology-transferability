"""simulation random_forest calibration implementation."""
from __future__ import annotations

import numpy as np
import torch
from model.common.observation import OrderedStageLink
from model.common.schema import N_STAGES
from model.common.state import _state
from simulation.common.objectives import _full_loss
from simulation.common.residual import _residual_data
from simulation.common.selection import _candidates, _selection


def _residual_fit(kind, cache, dates, visits, joint_weight, teacher, base, steps, seed, tune=None, fixed=False, teacher_curvature=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    if teacher_curvature is None:
        teacher_curvature = np.full(len(cache['raw']), base['curvature'])
    ids, x, valid, mean, scale = _residual_data(cache, dates, visits, joint_weight, teacher, teacher_curvature)
    link = OrderedStageLink()
    best, history = (None, [])
    from sklearn.ensemble import RandomForestRegressor
    rounds = int(np.ceil(steps / 40)) if steps else 0
    correction = np.zeros((len(cache['raw']), N_STAGES), np.float32)
    forests = []
    optimizer = torch.optim.Adam(link.parameters(), lr=0.01)
    for iteration in range(rounds + 1):
        if iteration:
            parameter = torch.tensor(correction, requires_grad=True)
            schedule = torch.tensor(np.nan_to_num(teacher), dtype=torch.float32) + parameter * torch.tensor(valid)
            schedule = torch.cummax(schedule.clamp_min(0), dim=1).values + torch.arange(N_STAGES) * 0.001
            loss = _full_loss(schedule, dates, visits, link, joint_weight)
            loss = loss + 0.001 * (schedule[ids, :-1] - schedule[ids, 1:]).clamp_min(0).mean()
            optimizer.zero_grad()
            loss.backward()
            gradient = -parameter.grad.detach().numpy() * max(1, len(ids)) * N_STAGES
            active = valid & np.isfinite(gradient) & (abs(gradient) > 1e-10)
            flat = np.flatnonzero(active.ravel())
            if len(flat):
                if len(flat) > 32768:
                    flat = rng.choice(flat, 32768, replace=False)
                forest = RandomForestRegressor(n_estimators=16, criterion='squared_error', max_depth=6, min_samples_leaf=max(2, min(20, len(flat) // 20)), max_features=0.7, max_samples=min(8192, len(flat)), random_state=seed + iteration, n_jobs=2)
                forest.fit(x.reshape(-1, x.shape[2])[flat], gradient.ravel()[flat].clip(-10, 10))
                delta = forest.predict(x[ids].reshape(-1, x.shape[2])).reshape(len(ids), N_STAGES)
                correction[ids] += 0.8 * delta * valid[ids]
                forests.append(forest)
            optimizer.step()
        step = min(steps, iteration * 40)
        if fixed and iteration == rounds or (not fixed and step in _candidates(steps)):
            artifact = dict(kind='RF', forests=list(forests), learning_rate=0.8, base=base)
            key, result = ((0.0, 0.0), {}) if tune is None else _selection(artifact, link, cache, *tune, joint_weight)
            history.append(dict(step=step, gradient_rounds=iteration, **result))
            if best is None or key < best[0]:
                best = (key, artifact, _state(link), step)
    return (best[1], best[2], best[3], history)


def calibrate(cache, dates, assessments, teacher, base, *, joint_weight=.25, steps=320, seed=17, tune=None, fixed=False, teacher_curvature=None):
    return _residual_fit('RF', cache, dates, assessments, joint_weight, teacher, base, steps, seed, tune, fixed, teacher_curvature)


FAMILY = 'residual_RF'


def run(**kwargs):
    """Calibrate this model and its required baseline on a declared data split."""
    from simulation.common.workflows import calibration
    return calibration(FAMILY, **kwargs)


def main():
    from simulation.common.workflows import main as workflow_main
    workflow_main(FAMILY, 'calibration')


if __name__ == '__main__':
    main()
