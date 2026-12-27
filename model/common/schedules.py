"""model common schedules implementation."""
from __future__ import annotations

import numpy as np
import torch
from model.common.schema import N_STAGES
from model.common.thermal import thermal_rate


def _progress(raw, lengths, response, curvature=1.):
    rate = thermal_rate(np.asarray(raw)[:, :, :2].mean(2), response, curvature).astype(np.float32)
    valid = np.arange(raw.shape[1])[None] < np.asarray(lengths)[:, None]
    return np.where(valid, rate, 0.).cumsum(1, dtype=np.float32)


def _crossings(progress, demands, lengths):
    """Differentiable within-day crossings with fitting-only tail extensions."""
    lengths = torch.as_tensor(lengths, device=progress.device, dtype=torch.long).clamp_min(1)
    target = demands[None].expand(len(progress), -1).contiguous()
    index = torch.searchsorted(progress.contiguous(), target, right=False)
    found = index < lengths[:, None]
    ix = torch.minimum(index, (lengths - 1)[:, None])
    current = progress.gather(1, ix)
    previous = progress.gather(1, (ix - 1).clamp_min(0))
    previous = torch.where(ix == 0, torch.zeros_like(previous), previous)
    date = (ix.to(progress.dtype) - 1 + (target - previous) / (current - previous).clamp_min(.01)).clamp_min(0)
    last = progress.gather(1, (lengths - 1)[:, None])
    extension = lengths[:, None] - 1 + (target - last) / (last / lengths[:, None]).clamp_min(.1)
    return torch.where(found, date, extension), found


def predict_thermal(artifact, raw, lengths, ids, extensions=False):
    """Accumulate the specified thermal response and find stage-threshold crossings."""
    ids = np.asarray(ids, int)
    if not len(ids):
        return np.empty((0, N_STAGES))
    progress = _progress(raw[ids], lengths[ids], artifact['response'], artifact['curvature'])
    with torch.no_grad():
        values, valid = _crossings(torch.tensor(progress), torch.tensor(artifact['thresholds']), lengths[ids])
    return values.numpy() if extensions else np.where(valid.numpy(), values.numpy(), np.nan)
