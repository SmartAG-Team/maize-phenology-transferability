"""simulation common weights implementation."""
from __future__ import annotations

import numpy as np
import pandas as pd


def fractional_categories(frame):
    """Each visit contributes total membership one across its allowed categories."""
    low = frame['category_lower' if 'category_lower' in frame else '_lo'].to_numpy(float)
    high = frame['category_upper' if 'category_upper' in frame else '_hi'].to_numpy(float)
    valid = np.isfinite(low) & np.isfinite(high) & (low >= 0) & (high <= 17) & (low <= high)
    valid &= (low == np.floor(low)) & (high == np.floor(high))
    if not valid.all():
        raise ValueError('Qualified development-category ranges required')
    columns = ['site', 'site_year'] + (['block'] if 'block' in frame else [])
    parts = []
    for category in range(18):
        active = (low <= category) & (high >= category)
        if not active.any():
            continue
        part = frame.loc[active, columns].copy()
        part['row'] = np.flatnonzero(active)
        part['head'] = category
        part['fraction'] = 1 / (high[active] - low[active] + 1)
        parts.append(part)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=columns + ['row', 'head', 'fraction'])


def category_weights(frame):
    """Equal categories, locations, years, then fractional within-year records."""
    if not len(frame):
        return np.empty(0)
    expanded = fractional_categories(frame)
    sites = expanded.groupby('head').site.transform('nunique')
    years = expanded.groupby(['head', 'site']).site_year.transform('nunique')
    mass = expanded.groupby(['head', 'site_year']).fraction.transform('sum')
    weight = expanded.fraction / (expanded['head'].nunique() * sites * years * mass)
    result = np.zeros(len(frame), float)
    np.add.at(result, expanded.row.to_numpy(int), weight.to_numpy(float))
    return result / result.sum()


def category_site_values(frame, values):
    """Equivalent category/site means for reporting and block resampling."""
    expanded = fractional_categories(frame)
    if 'evaluation_category' in frame and len(expanded):
        requested = frame.evaluation_category.to_numpy(int)
        expanded = expanded[expanded['head'].to_numpy(int) == requested[expanded.row.to_numpy(int)]].copy()
    if not len(expanded):
        return pd.DataFrame(columns=['head', 'site', 'block', 'value'])
    values = np.asarray(values, float)
    if values.shape != (len(frame),) or not np.isfinite(values).all():
        raise ValueError('Aligned finite scored values required')
    expanded['numerator'] = expanded.fraction * values[expanded.row.to_numpy(int)]
    yearly = expanded.groupby(['head', 'site', 'site_year', 'block'])[['numerator', 'fraction']].sum()
    yearly['value'] = yearly.numerator / yearly.fraction
    return yearly.value.groupby(['head', 'site', 'block']).mean().reset_index()
