"""simulation common reporting implementation."""
from __future__ import annotations

import numpy as np
import torch
from model.common.observation import CATEGORY_CODES, OrderedStageLink, STATISTICS
from model.common.state import _state
from simulation.common.objectives import _link_probability, range_nll
from simulation.common.observations import _weights


def _fit_reporting(prediction, visits, steps, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    link = OrderedStageLink()
    finite = np.isfinite(prediction[visits.u.to_numpy(int)]).all(1)
    v = visits.loc[finite]
    if len(v):
        optimizer = torch.optim.Adam(link.parameters(), lr=.025)
        weights = _weights(v, True)
        for _ in range(max(20, min(80, steps // 4))):
            sample = v.iloc[rng.choice(len(v), min(512, max(32, len(v))), replace=True, p=weights)]
            probability = _link_probability(link, prediction[sample.u.to_numpy(int)], sample)
            loss = range_nll(probability, sample._lo.to_numpy(), sample._hi.to_numpy()).mean() + link.penalty()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return dict(state=_state(link), statistics=list(STATISTICS), categories=CATEGORY_CODES.tolist(),
                fit_visit_rows=len(v), omitted_unresolved_schedule_rows=len(visits) - len(v),
                observed_phase_input=False, type='unconditional_ordered_logistic')
