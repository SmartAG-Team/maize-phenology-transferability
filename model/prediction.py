"""model prediction implementation."""
from __future__ import annotations

import numpy as np
import torch
from model.common.observation import OrderedStageLink, _statistics
from model.common.schema import FAMILIES, N_STAGES, VERSION
from model.common.state import _load_state


def stage_probabilities(bundle, family, predicted_dates, days, statistic):
    """Unconditional source-category probabilities; no observed stages as input."""
    prediction, days = np.asarray(predicted_dates, float), np.asarray(days, float)
    if prediction.shape != (len(days), N_STAGES) or len(statistic) != len(days):
        raise ValueError('Visit-aligned seventeen-date schedules, days and statistics required')
    answer = np.full((len(days), N_STAGES + 1), np.nan)
    good = ~np.isinf(prediction).any(1) & np.isfinite(days)
    if good.any():
        link = _load_state(OrderedStageLink(), bundle['links'][family]['state']).eval()
        with torch.no_grad():
            answer[good] = link(torch.tensor(prediction[good], dtype=torch.float32),
                torch.tensor(days[good], dtype=torch.float32), torch.tensor(_statistics(np.asarray(statistic)[good]))).numpy()
    return answer


def _predict_artifact(artifact, raw, lengths, context, units, ids, extensions=False):
    kind = artifact.get('kind')
    if kind == 'thermal':
        name = 'linear_thermal' if artifact.get('response') == 'linear' else 'beta_thermal'
    else:
        name = {'RF': 'random_forest', 'MLP': 'mlp', 'thermal_transformer': 'transformer'}.get(kind)
    if name is None:
        raise ValueError('Unsupported current model kind: ' + str(kind))
    from importlib import import_module
    return import_module('model.' + name + '.model').predict(artifact, raw, lengths, context, units, ids, extensions)


def predict_bundle(bundle, raw, lengths, context, units, ids):
    if bundle.get('version') != VERSION:
        raise ValueError('Unsupported model version')
    raw, lengths, context = np.asarray(raw, np.float32), np.asarray(lengths, int), np.asarray(context, np.float32)
    ids = np.asarray(ids, int)
    output = {}
    for family in FAMILIES:
        if family not in bundle.get('families', FAMILIES):
            continue
        values = _predict_artifact(bundle['models'][family], raw, lengths, context, units, ids)
        ordered = np.maximum.accumulate(np.where(np.isfinite(values), np.maximum(values, 0), np.inf), axis=1)
        output[family] = np.where(ordered < lengths[ids, None], ordered, np.nan)
    return output
