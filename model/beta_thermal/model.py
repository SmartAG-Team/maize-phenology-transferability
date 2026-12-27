"""model beta_thermal model implementation."""
from __future__ import annotations

import numpy as np
from pathlib import Path
from model.common.reference import _cardinals
from model.common.schedules import predict_thermal
from model.common.schema import VERSION
from model.common.thermal_parameters import load_parameters as _load_parameters


def beta_rate(mean_temperature, curvature=1.):
    """22 × [(Tc−T)/(Tc−To) × ((T−Tb)/(To−Tb))^((To−Tb)/(Tc−To))]^κ.

    Cardinal temperatures are fixed at 8, 30 and 44 °C. Rates vanish at and
    beyond the two limiting temperatures; missing temperatures remain NaN.
    Curvature may be a scalar or an aligned broadcastable array.
    """
    t = np.asarray(mean_temperature, dtype=float)
    kappa = np.asarray(curvature, dtype=float)
    if not np.isfinite(kappa).all() or (kappa <= 0).any():
        raise ValueError('Finite positive beta curvature required')
    base, optimum, maximum = _cardinals()
    interior = (t > base) & (t < maximum)
    # Clipping prevents fractional powers of negative values outside support.
    supported_temperature = np.clip(t, base, maximum)
    lower = (supported_temperature - base) / (optimum - base)
    upper = (maximum - supported_temperature) / (maximum - optimum)
    normalized = upper * lower ** ((optimum - base) / (maximum - optimum))
    rate = (optimum - base) * normalized ** kappa
    return np.where(np.isnan(t), np.nan, np.where(interior, rate, 0.))


def predict(artifact, raw, lengths, context, units, ids, extensions=False):
    if artifact.get('response') != 'beta':
        raise ValueError('Beta thermal artifact required')
    return predict_thermal(artifact, raw, lengths, ids, extensions)


def load_parameters(case, experiment=VERSION, path=None):
    """Load one split's calibrated beta curvature and stage thresholds."""
    path = Path(path) if path is not None else Path(__file__).with_name('parameters.json')
    return _load_parameters(path, 'nonlinear_T', case, experiment)

rate = beta_rate
