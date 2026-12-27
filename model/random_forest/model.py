"""model random_forest model implementation."""
from __future__ import annotations

import numpy as np
from model.common.features import _event
from model.common.schema import N_STAGES
from model.prediction import _predict_artifact


def predict(artifact, raw, lengths, context, units, ids, extensions=False):
    ids = np.asarray(ids, int)
    if not len(ids):
        return np.empty((0, N_STAGES))
    base = _predict_artifact(artifact['base'], raw, lengths, context, units, ids, extensions)
    features = _event(raw, lengths, context, ids, base, artifact['base']['response'], artifact['base']['curvature'])
    valid = np.isfinite(features).all(2)
    safe = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    correction = np.zeros(base.shape)
    for forest in artifact['forests']:
        correction += artifact['learning_rate'] * forest.predict(safe.reshape(-1, safe.shape[-1])).reshape(base.shape)
    result = base + np.where(valid, correction, 0.0)
    result = np.maximum.accumulate(np.where(np.isfinite(result), np.maximum(result, 0), np.inf), axis=1)
    if not extensions:
        result = np.where(np.isfinite(result) & (result >= 0) & (result < lengths[ids, None]), result, np.nan)
    return result
