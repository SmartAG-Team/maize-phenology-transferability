"""model common observation implementation."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn
from model.common.schema import N_STAGES


_ALIASES = {'app': 'application', 'mean': 'replicate_mean', 'min': 'minimum', 'max': 'maximum',
            'replicate_minimum': 'minimum', 'replicate_maximum': 'maximum', 'minmax': 'range',
            'replicate_range': 'range', 'replicate_majority': 'majority'}


STATISTICS = ('application', 'replicate_mean', 'majority', 'minimum', 'maximum', 'range', 'unknown')


CATEGORY_CODES = np.arange(18, dtype=int)


def _statistics(values):
    result = []
    for value in values:
        name = str(value).strip().casefold()
        name = _ALIASES.get(name, name)
        result.append(STATISTICS.index(name) if name in STATISTICS else STATISTICS.index('unknown'))
    return np.array(result, np.int64)


def category_bounds(frame):
    """Return category intervals; unknown observations remain NaN, never zero."""
    n = len(frame)
    if {'category_lower', 'category_upper'} <= set(frame):
        low = pd.to_numeric(frame.category_lower, errors='coerce').to_numpy(float)
        high = pd.to_numeric(frame.category_upper, errors='coerce').to_numpy(float)
        valid = np.isfinite(low) & np.isfinite(high) & (low >= 0) & (high <= N_STAGES) & (low <= high)
        valid &= (low == np.floor(low)) & (high == np.floor(high))
    else:
        low_code = pd.to_numeric(frame.get('lower_code', pd.Series(np.nan, index=frame.index)), errors='coerce').to_numpy(float)
        high_code = pd.to_numeric(frame.get('upper_code', pd.Series(np.nan, index=frame.index)), errors='coerce').to_numpy(float)
        valid = np.isfinite(low_code) & np.isfinite(high_code) & (low_code >= 9) & (high_code <= 99) & (low_code <= high_code)
        low = np.searchsorted(CATEGORY_CODES, low_code, side='right').astype(float) - 1
        high = np.searchsorted(CATEGORY_CODES, high_code, side='right').astype(float) - 1
    low = np.where(valid, low, np.nan)
    high = np.where(valid, high, np.nan)
    return low, high, valid


class OrderedStageLink(nn.Module):
    """Source stages at visits lie between ordered arrival times.

    An additional pre-emergence state precedes VE. No observed stage is a
    predictor. The reporting statistic is retained for audit and does not
    shift the predicted physiological schedule.
    """
    def __init__(self):
        super().__init__()
        self.log_day_scale = nn.Parameter(torch.tensor(np.log(2.), dtype=torch.float32))

    def forward(self, predicted_dates, days, statistic):
        if predicted_dates.ndim != 2 or predicted_dates.shape[1] != N_STAGES:
            raise ValueError('Seventeen stage times per visit required')
        days = torch.as_tensor(days, device=predicted_dates.device, dtype=predicted_dates.dtype)
        if days.shape != (len(predicted_dates),):
            raise ValueError('One observation day per predicted schedule required')
        safe = torch.nan_to_num(predicted_dates, nan=10000., posinf=10000., neginf=0.)
        ordered = torch.cummax(safe, dim=1).values
        scale = self.log_day_scale.exp().clamp(.5, 15.)
        arrived = torch.sigmoid((days[:, None] - ordered) / scale)
        probabilities = torch.cat([1 - arrived[:, :1], arrived[:, :-1] - arrived[:, 1:], arrived[:, -1:]], dim=1)
        probabilities = probabilities.clamp_min(1e-10)
        return probabilities / probabilities.sum(1, keepdim=True)

    def penalty(self):
        return .001 * (self.log_day_scale - np.log(2.)).square()
