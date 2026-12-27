"""Signed day errors for exact dates and growth stage assessments."""
import numpy as np
from model.common.schema import STAGES

WINDOW = (0., 366.)

def stage_interval_error(schedule, stage_index, elapsed_days, window=WINDOW):
    """Projection of assessment day onto [stage arrival, next arrival] minus day.

    R6 has no upper boundary. A missing next arrival is right-censored only for
    observations inside the archived 367-day window (days 0 through 366).
    A missing stage arrival always yields NaN. Closed endpoints deliberately
    score zero for both adjacent stages at a predicted transition.
    """
    schedule = np.asarray(schedule, float)
    stages = np.asarray(stage_index, int)
    days = np.asarray(elapsed_days, float)
    if schedule.shape != (len(days), len(STAGES)) or stages.shape != days.shape:
        raise ValueError('Aligned observation-by-17 schedules, stage indices and days required')
    if np.any((stages < 0) | (stages >= len(STAGES))):
        raise ValueError('Stage index outside the seventeen retained stages')
    lower = schedule[np.arange(len(days)), stages]
    terminal = stages == len(STAGES) - 1
    upper = schedule[np.arange(len(days)), np.minimum(stages + 1, len(STAGES) - 1)].copy()
    upper[terminal] = np.inf
    censored = ~terminal & ~np.isfinite(upper)
    in_window = (days >= window[0]) & (days <= window[1])
    upper[censored & in_window] = np.inf
    valid = np.isfinite(lower) & np.isfinite(days) & (np.isfinite(upper) | np.isposinf(upper))
    valid &= ~censored | in_window
    if np.any(valid & (upper < lower)):
        raise ValueError('Predicted stage boundaries must be ordered')
    error = np.full(len(days), np.nan)
    error[valid] = np.maximum(lower[valid], np.minimum(days[valid], upper[valid])) - days[valid]
    return error

