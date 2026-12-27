"""model common thermal implementation."""
from __future__ import annotations

import numpy as np
from model.common.reference import BETA_SOURCE_DOI


def thermal_rate(mean_temperature, response, curvature=1.):
    """Explicit dispatch keeps linear and beta-κ=1 distinct."""
    if response == 'linear':
        from model.linear_thermal.model import ocm_rate
        if not np.array_equal(np.asarray(curvature), np.asarray(1.)):
            raise ValueError('Linear response requires unit curvature')
        return ocm_rate(mean_temperature)
    if response == 'beta':
        from model.beta_thermal.model import beta_rate
        return beta_rate(mean_temperature, curvature)
    raise ValueError('Thermal response must be linear or beta')


def response_metadata(response, curvature=1.):
    thermal_rate(np.array([30.]), response, curvature)
    metadata = dict(response=response, curvature=float(curvature), cardinal_temperatures_c=dict(
        base=8., optimum=30., maximum=44.), peak_rate_equivalent_degree_days_per_day=22.)
    if response == 'beta':
        metadata.update(source_doi=BETA_SOURCE_DOI, source_equation='Yin et al. (1995), p.12, Eq.8b')
    return metadata
