"""Common ERA5-Land UTC forcing and complete annual reference climate.

Run with an Earth Engine-enabled Python environment and ``PYTHONPATH=code``.
No credentials are copied or written. Raw responses and hashed receipts make
the requested source pixels, calendars and unit conversion inspectable.
"""

from __future__ import annotations

import numpy as np

import pandas as pd

REFERENCE_DAYS = 10957

def native_cells(points):
    """Map source coordinates to the pixel centres of the DWD ERA5 grid."""
    out = points.copy()
    longitude = pd.to_numeric(out.longitude, errors='raise').to_numpy(float)
    latitude = pd.to_numeric(out.latitude, errors='raise').to_numpy(float)
    if not np.isfinite(longitude).all() or not np.isfinite(latitude).all():
        raise ValueError('Finite source coordinates required')
    columns = np.floor((longitude + 180.05) / .1 + 1e-9).astype(int)
    rows = np.floor((90.05 - latitude) / .1 + 1e-9).astype(int)
    out['weather_cell'] = [f'{x}_{y}' for x, y in zip(columns, rows)]
    out['weather_longitude'] = np.round(-180 + columns * .1, 7)
    out['weather_latitude'] = np.round(90 - rows * .1, 7)
    return out

def reference_complete(frame):
    return (frame.complete_years.eq(30) & frame.valid_days.eq(REFERENCE_DAYS)
            & frame.mat_c.notna() & frame.dtr_c.ge(0))

def assemble_das0(sowing_date, ordinals, temperature, horizon=367):
    """Return consecutive native days from sowing, stopping before missing data."""
    ordinals = np.asarray(ordinals, dtype=np.int64)
    temperature = np.asarray(temperature, dtype=np.float32)
    if temperature.shape != (len(ordinals), 2) or len(np.unique(ordinals)) != len(ordinals):
        raise ValueError('Unique aligned native daily weather required')
    first = np.datetime64(sowing_date, 'D').astype('int64')
    lookup = {int(day): value for day, value in zip(ordinals, temperature)}
    result = np.full((horizon, 2), np.nan, dtype=np.float32)
    length = 0
    for k in range(horizon):
        value = lookup.get(int(first + k))
        if value is None or not np.isfinite(value).all() or value[0] > value[1]:
            break
        if value[0] < -80 or value[1] > 65:
            break
        result[k] = value
        length += 1
    return result, length
