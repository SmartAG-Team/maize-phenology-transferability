"""model mlp model implementation."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from model.common.features import _event
from model.common.schema import N_STAGES
from model.common.state import _load_state
from model.prediction import _predict_artifact


def _mlp(n_features):
    model = nn.Sequential(nn.Linear(n_features, 48), nn.GELU(), nn.Linear(48, 32), nn.GELU(), nn.Linear(32, 1))
    nn.init.zeros_(model[-1].weight)
    nn.init.zeros_(model[-1].bias)
    return model


def predict(artifact, raw, lengths, context, units, ids, extensions=False):
    ids = np.asarray(ids, int)
    if not len(ids):
        return np.empty((0, N_STAGES))
    base = _predict_artifact(artifact['base'], raw, lengths, context, units, ids, extensions)
    features = _event(raw, lengths, context, ids, base, artifact['base']['response'], artifact['base']['curvature'])
    valid = np.isfinite(features).all(2)
    safe = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    model = _load_state(_mlp(features.shape[2]), artifact['state']).eval()
    with torch.no_grad():
        correction = model(torch.tensor((safe - artifact['mean']) / artifact['scale'], dtype=torch.float32)).squeeze(-1).numpy()
    result = base + np.where(valid, correction, 0.0)
    result = np.maximum.accumulate(np.where(np.isfinite(result), np.maximum(result, 0), np.inf), axis=1)
    if not extensions:
        result = np.where(np.isfinite(result) & (result >= 0) & (result < lengths[ids, None]), result, np.nan)
    return result
