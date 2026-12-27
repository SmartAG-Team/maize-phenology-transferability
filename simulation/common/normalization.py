"""simulation common normalization implementation."""
from __future__ import annotations

import numpy as np
from model.common.features import weekly_features


def source_normalizer(raw, lengths, ids):
    """Past-only weekly weather normalization over declared source prefixes."""
    ids = np.unique(np.asarray(ids, int))
    if not len(ids):
        return {'mean': np.zeros(18), 'scale': np.ones(18), 'source_units': []}
    features = weekly_features(np.asarray(raw)[ids])
    valid = np.arange(features.shape[1])[None] * 7 < np.asarray(lengths)[ids, None]
    values = features[valid].astype(float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError('Finite supervised-source weather prefixes required')
    return {'mean': values.mean(0), 'scale': values.std(0).clip(.05), 'source_units': ids.tolist()}
