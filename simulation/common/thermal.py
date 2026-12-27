"""simulation common thermal implementation."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from model.common.observation import OrderedStageLink
from model.common.reference import OCM_TEMPLATE
from model.common.schedules import _crossings, _progress
from model.common.schema import N_STAGES
from model.common.state import _state
from model.common.thermal import response_metadata
from simulation.common.objectives import _link_probability, range_nll
from simulation.common.observations import _weights
from simulation.common.selection import _candidates, _selection


def _initial(progress, dates):
    demand = np.full(N_STAGES, np.nan)
    weights = _weights(dates)
    for head in range(N_STAGES):
        mask = dates['head'].eq(head).to_numpy()
        q = dates.loc[mask]
        if not len(q):
            continue
        day = q.observed.to_numpy(float)
        left = np.floor(day).astype(int).clip(0, progress.shape[1] - 1)
        right = np.minimum(left + 1, progress.shape[1] - 1)
        row = q.u.to_numpy(int)
        values = progress[row, left] * (1 - day + np.floor(day)) + progress[row, right] * (day - np.floor(day))
        order = np.argsort(values)
        w = weights[mask][order]
        demand[head] = values[order][min(len(w) - 1, np.searchsorted(np.cumsum(w / w.sum()), .5))]
    known = np.isfinite(demand) & (demand > .01)
    if known.any():
        indices = np.flatnonzero(known)
        anchored = np.maximum.accumulate(demand[known]) + np.arange(known.sum()) * .01
        demand = np.interp(OCM_TEMPLATE, OCM_TEMPLATE[known], anchored)
        if indices[0] > 0:
            demand[:indices[0]] = OCM_TEMPLATE[:indices[0]] * anchored[0] / OCM_TEMPLATE[indices[0]]
        if indices[-1] < N_STAGES - 1:
            demand[indices[-1] + 1:] = OCM_TEMPLATE[indices[-1] + 1:] * anchored[-1] / OCM_TEMPLATE[indices[-1]]
    else:
        demand = OCM_TEMPLATE.copy()
    return np.maximum.accumulate(np.maximum(demand, .1)) + np.arange(N_STAGES) * .01


class _Thermal(nn.Module):
    def __init__(self, demand):
        super().__init__()
        gap = np.diff(np.r_[0., demand]).clip(.001)
        self.log_gaps = nn.Parameter(torch.tensor(np.log(gap), dtype=torch.float32))

    def demands(self):
        return self.log_gaps.clamp(-7, 10).exp().cumsum(0)


def _thermal_fit(cache, dates, visits, response, curvature, joint_weight, steps, seed, tune=None, fixed=False):
    torch.manual_seed(int(seed))
    rng = np.random.default_rng(seed)
    key = (response, float(curvature))
    if key not in cache['progress']:
        cache['progress'][key] = _progress(cache['raw'], cache['lengths'], response, curvature)
    progress = cache['progress'][key]
    initial = _initial(progress, dates)
    model, link = _Thermal(initial), OrderedStageLink()
    optim = torch.optim.Adam(list(model.parameters()) + list(link.parameters()), lr=.008)
    dw, vw = _weights(dates), _weights(visits, True)
    best, history = None, []
    candidates = _candidates(steps)
    for step in range(steps + 1):
        if step:
            dq = dates.iloc[rng.choice(len(dates), min(256, max(32, len(dates))), replace=True, p=dw)] if len(dates) else dates
            vq = visits.iloc[rng.choice(len(visits), min(128, max(32, len(visits))), replace=True, p=vw)] if len(visits) and joint_weight > 0 else visits.iloc[:0]
            ids = np.unique(np.r_[dq.u.to_numpy(int), vq.u.to_numpy(int)])
            value, _ = _crossings(torch.tensor(progress[ids]), model.demands(), cache['lengths'][ids])
            index = {u: i for i, u in enumerate(ids)}
            loss = value.sum() * 0
            if len(dq):
                p = value[torch.tensor(dq.u.map(index).to_numpy()), torch.tensor(dq['head'].to_numpy())]
                loss = loss + (p - torch.tensor(dq.observed.to_numpy(), dtype=torch.float32)).abs().mean() / 10
            if len(vq):
                probability = _link_probability(link, value[torch.tensor(vq.u.map(index).to_numpy())], vq)
                loss = loss + joint_weight * range_nll(probability, vq._lo.to_numpy(), vq._hi.to_numpy()).mean() + link.penalty()
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite mixed thermal fitting loss')
            optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(link.parameters()), 5)
            optim.step()
        if (fixed and step == steps) or (not fixed and step in candidates):
            artifact = dict(kind='thermal', **response_metadata(response, curvature),
                thresholds=model.demands().detach().numpy().copy(),
                threshold_estimation='joint mixed-loss Adam calibration; weighted DWD medians initialize only',
                calibration_updates=int(step))
            key, result = ((0., 0.), {}) if tune is None else _selection(artifact, link, cache, *tune, joint_weight)
            eligible = bool(step > 0 or steps == 0)
            history.append(dict(step=step, response=response, curvature=float(curvature),
                selection_eligible=eligible, **result))
            if eligible and (best is None or key < best[0]):
                best = (key, artifact, _state(link), step)
    return best[1], best[2], best[3], history
