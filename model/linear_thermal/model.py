"""model linear_thermal model implementation."""
from __future__ import annotations

import numpy as np
from pathlib import Path
from model.common.reference import _cardinals
from model.common.schedules import predict_thermal
from model.common.schema import VERSION
from model.common.thermal_parameters import load_parameters as _load_parameters


def ocm_rate(mean_temperature):
    """Unmodified piecewise linear triangular maize thermal rate, equivalent °Cd/day."""
    t = np.asarray(mean_temperature, dtype=float)
    base, optimum, maximum = _cardinals()
    rate = np.where(t <= optimum, t - base, (maximum - t) * (optimum - base) / (maximum - optimum))
    rate = np.maximum(rate, 0.)
    return np.where((t < base) | (t > maximum), 0., rate)


def predict(artifact, raw, lengths, context, units, ids, extensions=False):
    return predict_thermal(artifact, raw, lengths, ids, extensions)


def load_parameters(case, experiment=VERSION, path=None):
    """Load one split's calibrated linear-thermal thresholds."""
    path = Path(path) if path is not None else Path(__file__).with_name('parameters.json')
    return _load_parameters(path, 'T', case, experiment)

rate = ocm_rate
