"""simulation transformer calibration implementation."""
from __future__ import annotations

import numpy as np
import torch
from model.common.features import weekly_features
from model.common.observation import OrderedStageLink
from model.common.schedules import _crossings
from model.common.state import _device, _state
from model.common.thermal import response_metadata
from model.linear_thermal.model import ocm_rate
from model.transformer.model import ThermalTransformer
from simulation.common.normalization import source_normalizer
from simulation.common.objectives import _link_probability, range_nll
from simulation.common.observations import _effective_ids, _weights
from simulation.common.selection import _candidates, _selection


def _neural_fit(cache, dates, visits, joint_weight, base, steps, seed, tune=None, fixed=False):
    device = _device()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    ids = _effective_ids(dates, visits, joint_weight)
    norm = source_normalizer(cache['raw'], cache['lengths'], ids)
    features = weekly_features(cache['raw'])
    features = (features - norm['mean']) / norm['scale']
    features = np.concatenate([features, np.zeros((*features.shape[:2], 5), np.float32)], 2).astype(np.float32)
    rate = ocm_rate(cache['raw'][:, :, :2].mean(2)).astype(np.float32)
    model = ThermalTransformer(base['thresholds'], 23).to(device)
    link = OrderedStageLink().to(device)
    parameters = list(model.parameters()) + list(link.parameters())
    optim = torch.optim.AdamW(parameters, lr=.001, weight_decay=.0001)
    dw, vw = _weights(dates), _weights(visits, True)
    best, history = None, []
    for step in range(steps + 1):
        if step:
            dq = dates.iloc[rng.choice(len(dates), min(192, max(32, len(dates))), replace=True, p=dw)] if len(dates) else dates
            vq = visits.iloc[rng.choice(len(visits), min(64, max(16, len(visits))), replace=True, p=vw)] if len(visits) and joint_weight > 0 else visits.iloc[:0]
            ii = np.unique(np.r_[dq.u.to_numpy(int), vq.u.to_numpy(int)])
            model.train()
            progress = model.progress(torch.tensor(features[ii], device=device), torch.tensor(rate[ii], device=device),
                torch.tensor(cache['lengths'][ii], device=device))
            p, _ = _crossings(progress, model.demands(), cache['lengths'][ii])
            row = {u: i for i, u in enumerate(ii)}
            loss = p.sum() * 0
            if len(dq):
                value = p[torch.tensor(dq.u.map(row).to_numpy(), device=device), torch.tensor(dq['head'].to_numpy(), device=device)]
                loss = loss + (value - torch.tensor(dq.observed.to_numpy(), device=device, dtype=torch.float32)).abs().mean() / 10
            if len(vq):
                pp = _link_probability(link, p[torch.tensor(vq.u.map(row).to_numpy(), device=device)], vq)
                loss = loss + joint_weight * range_nll(pp, vq._lo.to_numpy(), vq._hi.to_numpy()).mean() + link.penalty()
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite mixed thermal Transformer loss')
            optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 5)
            optim.step()
        if (fixed and step == steps) or (not fixed and step in _candidates(steps)):
            artifact = dict(kind='thermal_transformer', **response_metadata('linear'),
                initial=np.asarray(base['thresholds']), state=_state(model), normalizer=norm)
            key, result = ((0., 0.), {}) if tune is None else _selection(artifact, link, cache, *tune, joint_weight)
            history.append(dict(step=step, **result))
            if not fixed and steps >= 80:
                print(f'joint_select thermal_transformer budget={steps} updates={step} '
                      f'loss={result.get("combined_selection_loss")} invalid={result.get("invalid_fraction")}', flush=True)
            if best is None or key < best[0]:
                best = (key, artifact, _state(link), step)
    return best[1], best[2], best[3], history


def calibrate(cache, dates, assessments, base, *, joint_weight=.25, steps=320, seed=17, tune=None, fixed=False):
    return _neural_fit(cache, dates, assessments, joint_weight, base, steps, seed, tune, fixed)


FAMILY = 'thermal_transformer'


def run(**kwargs):
    """Calibrate this model and its required baseline on a declared data split."""
    from simulation.common.workflows import calibration
    return calibration(FAMILY, **kwargs)


def main():
    from simulation.common.workflows import main as workflow_main
    workflow_main(FAMILY, 'calibration')


if __name__ == '__main__':
    main()
