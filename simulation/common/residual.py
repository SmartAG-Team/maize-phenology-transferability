"""simulation common residual implementation."""
from __future__ import annotations

import numpy as np
from model.common.features import _event
from model.common.schema import N_STAGES
from simulation.common.observations import _effective_ids


def _residual_data(cache, dates, visits, joint_weight, teacher, teacher_curvature):
    ids = _effective_ids(dates, visits, joint_weight)
    features = _event(cache['raw'], cache['lengths'], cache['context'], ids, teacher[ids],
        'beta', np.asarray(teacher_curvature)[ids])
    good = np.isfinite(features).all(2)
    finite = features[good]
    mean = finite.mean(0) if len(finite) else np.zeros(features.shape[2])
    scale = finite.std(0).clip(.05) if len(finite) else np.ones(features.shape[2])
    x = np.zeros((len(cache['raw']), N_STAGES, features.shape[2]), np.float32)
    valid = np.zeros((len(cache['raw']), N_STAGES), bool)
    x[ids], valid[ids] = np.nan_to_num(features), good
    return ids, x, valid, mean, scale


def _residual_fit(kind, *args, **kwargs):
    if kind == 'RF':
        from simulation.random_forest.calibration import _residual_fit as fit
    elif kind == 'MLP':
        from simulation.mlp.calibration import _residual_fit as fit
    else:
        raise ValueError('Residual kind must be RF or MLP')
    return fit(kind, *args, **kwargs)
