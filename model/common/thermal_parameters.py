"""Read calibrated thermal parameters from model-local JSON files."""
import json
from pathlib import Path

import numpy as np

from .checkpoints import _thermal
from .schema import STAGES, VERSION

FORMAT = 'maize_phenology_thermal_parameters_v1'


def load_parameters(path, family, case, experiment=VERSION):
    data = json.loads(Path(path).read_text())
    if (data.get('format') != FORMAT or data.get('model_version') != VERSION
            or data.get('family') != family or data.get('stage_order') != list(STAGES)):
        raise ValueError('Unsupported thermal parameter file or family')
    if family not in ['T', 'nonlinear_T']:
        raise ValueError('A thermal model family is required')
    try:
        record = data['experiments'][experiment][case]
    except KeyError as error:
        raise ValueError('Unknown calibration experiment or case: ' + str(case)) from error
    artifact = dict(record['parameters'])
    thresholds = artifact.get('thresholds', {})
    if set(thresholds) != set(STAGES):
        raise ValueError('One calibrated threshold per retained stage required')
    dtype = np.dtype(record['threshold_dtype'])
    if dtype.kind != 'f':
        raise ValueError('Floating-point thermal thresholds required')
    artifact['thresholds'] = np.asarray([thresholds[stage] for stage in STAGES], dtype=dtype)
    _thermal(artifact, 'linear' if family == 'T' else 'beta')
    return artifact
