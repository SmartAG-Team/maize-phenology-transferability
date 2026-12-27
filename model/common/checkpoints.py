"""Self-contained, checksum-bound checkpoints for individual fitted models."""
import json
from pathlib import Path
import pickle

import numpy as np

from .artifacts import sha
from .schema import FAMILIES, N_STAGES, STAGES, VERSION
from .thermal import response_metadata
from data_paths import resolve_legacy_path

FORMAT = 'maize_phenology_model_weights_v1'
KINDS = dict(T='thermal', nonlinear_T='thermal', residual_RF='RF',
    residual_MLP='MLP', thermal_transformer='thermal_transformer')


def _thermal(artifact, response):
    if artifact.get('kind') != 'thermal' or artifact.get('response') != response:
        raise ValueError('Checkpoint thermal response differs')
    expected = response_metadata(response, artifact.get('curvature', np.nan))
    if any(artifact.get(key) != value for key, value in expected.items()):
        raise ValueError('Checkpoint thermal provenance differs')
    thresholds = np.asarray(artifact.get('thresholds'), float)
    if thresholds.shape != (N_STAGES,) or not np.isfinite(thresholds).all() or (np.diff(np.r_[0., thresholds]) <= 0).any():
        raise ValueError('Positive ordered seventeen-stage thresholds required')


def validate(checkpoint):
    if checkpoint.get('checkpoint_format') != FORMAT or checkpoint.get('version') != VERSION:
        raise ValueError('Unsupported individual model checkpoint')
    families = checkpoint.get('families', [])
    if len(families) != 1 or families[0] not in FAMILIES:
        raise ValueError('One supported checkpoint family required')
    family = families[0]
    if checkpoint.get('stage_order') != list(STAGES) or set(checkpoint.get('models', {})) != {family}:
        raise ValueError('Checkpoint stage order or model family differs')
    artifact = checkpoint['models'][family]
    if artifact.get('kind') != KINDS[family]:
        raise ValueError('Checkpoint model kind differs from family')
    if family in ['T', 'nonlinear_T']:
        _thermal(artifact, 'linear' if family == 'T' else 'beta')
    if family in ['residual_RF', 'residual_MLP']:
        _thermal(artifact.get('base', {}), 'beta')
    if family == 'thermal_transformer':
        expected = response_metadata('linear')
        if any(artifact.get(key) != value for key, value in expected.items()):
            raise ValueError('Transformer thermal provenance differs')
        initial = np.asarray(artifact.get('initial'), float)
        if initial.shape != (N_STAGES,) or not np.isfinite(initial).all() or (initial <= 0).any() or (np.diff(initial) < 0).any():
            raise ValueError('Valid Transformer initial thresholds required')
    if family in ['residual_MLP', 'thermal_transformer']:
        state = artifact.get('state', {})
        if not state or not all(np.isfinite(np.asarray(value)).all() for value in state.values()):
            raise ValueError('Finite fitted neural weights required')
    if family in ['residual_MLP', 'thermal_transformer']:
        normalizer = artifact['normalizer'] if family == 'thermal_transformer' else artifact
        mean, scale = np.asarray(normalizer.get('mean')), np.asarray(normalizer.get('scale'))
        if mean.ndim != 1 or mean.shape != scale.shape or not np.isfinite(mean).all() or not np.isfinite(scale).all() or (scale <= 0).any():
            raise ValueError('Finite checkpoint feature normalization required')
    if family == 'residual_RF' and ('forests' not in artifact or not np.isfinite(artifact.get('learning_rate', np.nan))):
        raise ValueError('Fitted random-forest artifact required')
    if set(checkpoint.get('links', {})) != {family}:
        raise ValueError('Checkpoint reporting link differs from family')
    return family


def load_index(path, family=None):
    path = resolve_legacy_path(path)
    index = json.loads(path.read_text())
    if index.get('format') != FORMAT or index.get('model_version') != VERSION or index.get('stage_order') != list(STAGES):
        raise ValueError('Unsupported model checkpoint index')
    declared = index.get('family')
    if declared not in FAMILIES or (family is not None and family != declared):
        raise ValueError('Requested family differs from checkpoint index')
    weights = path.parent / index['weights']
    if weights.resolve().parent != path.parent.resolve():
        raise ValueError('Checkpoint weights must be beside their index')
    if sha(weights) != index['weights_sha256']:
        raise ValueError('Model weights checksum differs')
    with weights.open('rb') as stream:
        checkpoint = pickle.load(stream)
    if validate(checkpoint) != declared:
        raise ValueError('Weights family differs from checkpoint index')
    return declared, checkpoint


def fit_directory(path):
    """Resolve split memberships for either checkpoint or original bundle indexes."""
    path = resolve_legacy_path(path)
    if path.suffix == '.json':
        index = json.loads(path.read_text())
        if index.get('format') == FORMAT:
            return resolve_legacy_path(path.parent / index['source']['fit_directory'])
        return path.parent.parent.parent.resolve()
    return path.parent.resolve()
