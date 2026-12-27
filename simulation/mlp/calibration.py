"""simulation mlp calibration implementation."""
from __future__ import annotations

import numpy as np
import torch
from model.common.observation import OrderedStageLink
from model.common.schema import N_STAGES
from model.common.state import _state
from model.mlp.model import _mlp
from simulation.common.objectives import _link_probability, range_nll
from simulation.common.observations import _weights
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
    model = _mlp(x.shape[2])
    optim = torch.optim.AdamW(list(model.parameters()) + list(link.parameters()), lr=0.003, weight_decay=0.001)
    dw, vw = (_weights(dates), _weights(visits, True))
    for step in range(steps + 1):
        if step:
            dq = dates.iloc[rng.choice(len(dates), min(256, max(32, len(dates))), replace=True, p=dw)] if len(dates) else dates
            vq = visits.iloc[rng.choice(len(visits), min(128, max(32, len(visits))), replace=True, p=vw)] if len(visits) and joint_weight > 0 else visits.iloc[:0]
            ii = np.unique(np.r_[dq.u.to_numpy(int), vq.u.to_numpy(int)])
            correction = model(torch.tensor((x[ii] - mean) / scale, dtype=torch.float32)).squeeze(-1)
            p = torch.tensor(np.nan_to_num(teacher[ii]), dtype=torch.float32) + correction * torch.tensor(valid[ii])
            p = torch.cummax(p.clamp_min(0), dim=1).values + torch.arange(N_STAGES) * 0.001
            row = {u: i for i, u in enumerate(ii)}
            loss = p.sum() * 0
            if len(dq):
                prediction = p[torch.tensor(dq.u.map(row).to_numpy()), torch.tensor(dq['head'].to_numpy())]
                loss = loss + (prediction - torch.tensor(dq.observed.to_numpy(), dtype=torch.float32)).abs().mean() / 10
            if len(vq):
                pp = _link_probability(link, p[torch.tensor(vq.u.map(row).to_numpy())], vq)
                loss = loss + joint_weight * range_nll(pp, vq._lo.to_numpy(), vq._hi.to_numpy()).mean() + link.penalty()
            loss = loss + 0.001 * (p[:, :-1] - p[:, 1:]).clamp_min(0).mean()
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite mixed residual MLP loss')
            optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(link.parameters()), 5)
            optim.step()
        if fixed and step == steps or (not fixed and step in _candidates(steps)):
            artifact = dict(kind='MLP', state=_state(model), mean=mean, scale=scale, base=base)
            key, result = ((0.0, 0.0), {}) if tune is None else _selection(artifact, link, cache, *tune, joint_weight)
            history.append(dict(step=step, **result))
            if not fixed and steps >= 80:
                print(f"joint_select residual_MLP budget={steps} updates={step} loss={result.get('combined_selection_loss')} invalid={result.get('invalid_fraction')}", flush=True)
            if best is None or key < best[0]:
                best = (key, artifact, _state(link), step)
    return (best[1], best[2], best[3], history)


def calibrate(cache, dates, assessments, teacher, base, *, joint_weight=.25, steps=320, seed=17, tune=None, fixed=False, teacher_curvature=None):
    return _residual_fit('MLP', cache, dates, assessments, joint_weight, teacher, base, steps, seed, tune, fixed, teacher_curvature)


FAMILY = 'residual_MLP'


def run(**kwargs):
    """Calibrate this model and its required baseline on a declared data split."""
    from simulation.common.workflows import calibration
    return calibration(FAMILY, **kwargs)


def main():
    from simulation.common.workflows import main as workflow_main
    workflow_main(FAMILY, 'calibration')


if __name__ == '__main__':
    main()
