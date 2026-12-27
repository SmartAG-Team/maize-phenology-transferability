"""model common features implementation."""
from __future__ import annotations

import numpy as np
from model.common.schema import N_STAGES
from model.common.thermal import thermal_rate


def _event(raw, lengths, context, ids, baseline, response, curvature):
    from types import SimpleNamespace
    data = SimpleNamespace(raw=raw, lengths=lengths, train_lengths=lengths, context=context)
    return event_features(data, np.asarray(ids, int), np.asarray(baseline, float), train=False,
        response=response, curvature=curvature)


def event_features(data, ids, base, train=False, *, response='beta', curvature=1.):
    ids = np.asarray(ids, int)
    raw = np.asarray(data.raw)[ids]
    n, horizon, _ = raw.shape
    lengths = np.asarray(data.train_lengths if train else data.lengths)[ids]
    channels = np.concatenate([raw, raw[:, :, :2].mean(2, keepdims=True)], 2)
    cumulative = np.pad(channels.cumsum(1), ((0, 0), (1, 0), (0, 0)))
    square = np.pad((channels ** 2).cumsum(1), ((0, 0), (1, 0), (0, 0)))
    kappa = np.asarray(curvature, float)
    if kappa.ndim == 1:
        if kappa.shape != (n,):
            raise ValueError('One teacher curvature per feature unit required')
        kappa = kappa[:, None]
    gdd = np.pad(thermal_rate(raw[:, :, :2].mean(2), response, kappa).cumsum(1), ((0, 0), (1, 0)))
    rows, output = np.arange(n), []
    previous = np.column_stack([np.zeros(n), base[:, :-1]])
    for head in range(N_STAGES):
        day = base[:, head]
        end = np.floor(np.nan_to_num(day, nan=0)).astype(int).clip(0, horizon - 1) + 1
        values = [data.context[ids], np.column_stack([day / 180, np.nan_to_num(previous[:, head]) / 180,
            (day - np.nan_to_num(previous[:, head])) / 180]), np.broadcast_to(np.eye(N_STAGES)[head], (n, N_STAGES))]
        for window in [horizon, 7, 30]:
            start = np.maximum(0, end - window)
            count = (end - start)[:, None]
            mean = (cumulative[rows, end] - cumulative[rows, start]) / count
            variance = np.maximum(0, (square[rows, end] - square[rows, start]) / count - mean ** 2)
            values.extend([mean, np.sqrt(variance)])
        values.append((gdd[rows, end] / 1000)[:, None])
        feature = np.column_stack(values)
        feature[~np.isfinite(day) | (day < 0) | (day >= lengths)] = np.nan
        output.append(feature)
    return np.stack(output, 1).astype(np.float32)


def weekly_features(raw):
    """Past-only daily summaries sampled at DAS 0, 7, ... 364."""
    raw=np.asarray(raw,np.float32);n,t,_=raw.shape;days=np.arange(0,t,7)
    low,high,light=np.moveaxis(raw,2,0);mean=(low+high)/2
    gdd=(np.clip(low,8,30)+np.clip(high,8,30))/2-8
    def roll(x,w):
        c=np.pad(x.cumsum(1),((0,0),(1,0)));ends=days+1;starts=np.maximum(ends-w,0)
        return (c[:,ends]-c[:,starts])/(ends-starts)
    values=[low[:,days],high[:,days],light[:,days],mean[:,days],(high-low)[:,days],gdd[:,days],
        np.maximum(high[:,days]-30,0),np.broadcast_to(days[None]/366,(n,len(days))),
        gdd.cumsum(1)[:,days]/1000,mean.cumsum(1)[:,days]/1000,light.cumsum(1)[:,days]/1000,
        roll(gdd,7),roll(gdd,30),roll(mean,7),roll(mean,30),np.zeros((n,len(days))),
        roll(light,7),roll(light,30)]
    return np.stack(values,2).astype(np.float32)
