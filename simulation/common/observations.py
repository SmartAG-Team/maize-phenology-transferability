"""simulation common observations implementation."""
from __future__ import annotations

import numpy as np
import pandas as pd
from model.common.observation import _statistics, category_bounds
from model.common.schema import N_STAGES
from simulation.common.weights import category_weights


def _weights(frame, visits=False):
    if not len(frame):
        return np.empty(0)
    if '_source_mass' in frame:
        if 'source' not in frame or visits:
            raise ValueError('Explicit source masses require source-labelled date targets')
        if set(frame.source.unique()) != {'DWD', 'C2D2'}:
            raise ValueError('Explicit source masses require both observation sources')
        weights = np.zeros(len(frame), float)
        masses = []
        for source in frame.source.unique():
            mask = frame.source.eq(source).to_numpy()
            values = frame.loc[mask, '_source_mass'].to_numpy(float)
            if not np.isfinite(values).all() or (values <= 0).any() or not np.all(values == values[0]):
                raise ValueError('Each source must have one positive, finite source mass')
            weights[mask] = values[0] * _weights(frame.loc[mask].drop(columns='_source_mass'))
            masses.append(values[0])
        return weights / sum(masses)
    if visits:
        return category_weights(frame)
    f = frame.copy()
    f['_outcome'] = f['head'].astype(str)
    a = f.groupby('_outcome').site.transform('nunique')
    b = f.groupby(['_outcome', 'site']).site_year.transform('nunique')
    c = f.groupby(['_outcome', 'site_year']).u.transform('size')
    values = (1 / (f._outcome.nunique() * a * b * c)).to_numpy(float)
    return values / values.sum()


def _attach(frame, units):
    result = frame.copy()
    if not len(result):
        for name in ['u', 'site', 'site_year']:
            if name not in result:
                result[name] = pd.Series(dtype=int if name == 'u' else str)
        return result
    result['u'] = pd.to_numeric(result.u, errors='raise').astype(int)
    lookup = units.set_index('u')
    for name in ['site', 'site_year']:
        if name not in result:
            result[name] = result.u.map(lookup[name])
    return result


def _admit(dates, visits, ids, lengths, units):
    d = _attach(dates[dates.u.isin(ids)], units)
    v = _attach(visits[visits.u.isin(ids)], units)
    observed = pd.to_numeric(d.get('observed', pd.Series(dtype=float)), errors='coerce')
    heads = pd.to_numeric(d.get('head', pd.Series(dtype=float)), errors='coerce')
    good = observed.notna() & heads.isin(range(N_STAGES)) & observed.ge(0)
    good &= observed.to_numpy() < lengths[d.u.to_numpy(int)]
    d = d.loc[good].copy()
    d['observed'] = pd.to_numeric(d.observed).astype(float)
    d['head'] = pd.to_numeric(d['head']).astype(int)
    low, high, good = category_bounds(v)
    days = pd.to_numeric(v.get('visit_das', pd.Series(dtype=float)), errors='coerce').to_numpy(float)
    good &= np.isfinite(days) & (days >= 0) & (days < lengths[v.u.to_numpy(int)])
    v['_lo'], v['_hi'] = low, high
    v = v.loc[good].copy()
    v['_lo'], v['_hi'] = v._lo.astype(int), v._hi.astype(int)
    v['visit_das'] = pd.to_numeric(v.visit_das).astype(float)
    v['_stat'] = _statistics(v.get('statistic', pd.Series('unknown', index=v.index)))
    return d.reset_index(drop=True), v.reset_index(drop=True)


def _effective_ids(dates, visits, joint_weight):
    values = dates.u.to_numpy(int)
    if joint_weight > 0:
        values = np.r_[values, visits.u.to_numpy(int)]
    return np.unique(values)
