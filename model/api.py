"""Portable versioned prediction and checksum-protected model indexes."""
from dataclasses import dataclass
from pathlib import Path
import json
import pickle

import numpy as np

from .common.schema import N_STAGES, STAGES, VERSION
from . import prediction as learning
from .common.artifacts import sha
from .common.checkpoints import FORMAT as CHECKPOINT_FORMAT, load_index, validate as validate_checkpoint
from data_paths import resolve_legacy_path


@dataclass
class IowaModel:
    family: str
    bundle: dict


def _validate_bundle(bundle):
    if bundle.get('checkpoint_format') == CHECKPOINT_FORMAT:
        validate_checkpoint(bundle)
        return
    if bundle.get('version') != VERSION:
        raise ValueError('Unsupported beta model version')
    declared = tuple(bundle.get('families', ()))
    if declared[:len(learning.FAMILIES)] != learning.FAMILIES or len(declared) not in [len(learning.FAMILIES), len(learning.FAMILIES) + 1]:
        raise ValueError('Unsupported bundle family order')
    if set(bundle.get('models', {})) != set(declared):
        raise ValueError('Bundle models differ from declared families')
    for family, response in [('T', 'linear'), ('nonlinear_T', 'beta'), ('thermal_transformer', 'linear')]:
        artifact = bundle['models'][family]
        if artifact.get('response') != response or 'alpha' in artifact:
            raise ValueError('Frozen beta bundle thermal response differs')
        if family != 'thermal_transformer':
            threshold = np.asarray(artifact.get('thresholds'), float)
            if threshold.shape != (N_STAGES,) or not np.isfinite(threshold).all() or (np.diff(np.r_[0, threshold]) <= 0).any():
                raise ValueError('Positive ordered seventeen-stage thresholds required')
        from .common.thermal import response_metadata
        expected = response_metadata(response, artifact.get('curvature', np.nan))
        if any(artifact.get(key) != value for key, value in expected.items()):
            raise ValueError('Frozen beta response provenance differs')
    baseline = bundle['models']['nonlinear_T']
    for family in ['residual_RF', 'residual_MLP']:
        base = bundle['models'][family].get('base', {})
        if base.get('response') != 'beta' or base.get('curvature') != baseline['curvature']:
            raise ValueError('Residual model requires calibrated beta baseline')
        if not np.array_equal(base.get('thresholds'), baseline['thresholds']):
            raise ValueError('Residual beta baseline thresholds differ')


def save_family_indexes(bundle_path):
    bundle_path = resolve_legacy_path(bundle_path)
    with bundle_path.open('rb') as stream:
        bundle = pickle.load(stream)
    if bundle.get('checkpoint_format') == CHECKPOINT_FORMAT:
        raise ValueError('Family indexes require a joint calibration bundle')
    _validate_bundle(bundle)
    paths = []
    for family in learning.FAMILIES:
        if family not in bundle['models']:
            continue
        path = bundle_path.parent / 'model' / family / 'model.json'
        payload = dict(format=VERSION, family=family, stage_order=list(STAGES),
            bundle='../../bundle.pkl', bundle_sha256=sha(bundle_path))
        if path.exists() and json.loads(path.read_text()) != payload:
            raise ValueError('Existing model index differs from frozen bundle')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2) + '\n')
        paths.append(path)
    return paths


def load(path, family=None):
    path = resolve_legacy_path(path)
    if path.suffix == '.json':
        index = json.loads(path.read_text())
        if index.get('format') == CHECKPOINT_FORMAT:
            selected, checkpoint = load_index(path, family)
            return IowaModel(selected, checkpoint)
        if index.get('format') != VERSION or index.get('stage_order') != list(STAGES):
            raise ValueError('Unsupported model index version or stage order')
        if family is not None and family != index['family']:
            raise ValueError('Requested family differs from model index')
        family = family or index['family']
        path = path.parent / index['bundle']
        if sha(path) != index['bundle_sha256']:
            raise ValueError('Model bundle checksum differs')
    if family not in learning.FAMILIES:
        raise ValueError('A supported model family is required')
    with path.open('rb') as stream:
        bundle = pickle.load(stream)
    _validate_bundle(bundle)
    if family not in bundle['models']:
        raise ValueError('Missing supported model family')
    return IowaModel(family, bundle)


def predict(model, raw, lengths, context, units, ids=None):
    _validate_bundle(model.bundle)
    raw, lengths, context = np.asarray(raw, np.float32), np.asarray(lengths), np.asarray(context, np.float32)
    if raw.ndim != 3 or raw.shape[2] != 3 or len(units) != len(raw):
        raise ValueError('Aligned raw[N,H,3] and units required')
    if lengths.shape != (len(raw),) or not np.isfinite(lengths).all() or (lengths != np.floor(lengths)).any():
        raise ValueError('One finite integer weather length per unit required')
    if (lengths < 0).any() or (lengths > raw.shape[1]).any():
        raise ValueError('Weather lengths must lie within the supplied horizon')
    if context.ndim != 2 or len(context) != len(raw) or context.shape[1] < 2:
        raise ValueError('Aligned climate context with at least two columns required')
    selected = np.arange(len(units)) if ids is None else np.asarray(ids)
    if selected.ndim != 1 or not np.isfinite(selected).all() or (selected != np.floor(selected)).any():
        raise ValueError('One-dimensional integer unit indices required')
    if (selected < 0).any() or (selected >= len(raw)).any():
        raise ValueError('Unit indices outside supplied arrays')
    if not len(selected):
        return np.empty((0, N_STAGES))
    selected, lengths = selected.astype(int), lengths.astype(int)
    return learning._predict_artifact(model.bundle['models'][model.family], raw, lengths, context, units, selected)


def stage_at_day(predicted_dates, days):
    predicted_dates, days = np.asarray(predicted_dates, float), np.asarray(days, float)
    if predicted_dates.shape != (len(days), N_STAGES):
        raise ValueError('Aligned days and seventeen-stage schedules required')
    return (days[:, None] >= np.where(np.isfinite(predicted_dates), predicted_dates, np.inf)).sum(1) - 1
