"""Fixed maize reference parameters and calibration initialization thresholds."""
import json
from pathlib import Path
import numpy as np
from .schema import STAGES

CONFIG = json.loads(Path(__file__).with_name('reference_parameters.json').read_text())['configuration']
CARDINAL = CONFIG['MAIZE_CARDINAL_TEMPERATURES']
OCM_TEMPLATE = np.array([CONFIG['MAIZE_STAGE_THRESHOLDS']['middle'][stage] for stage in STAGES], float)
BETA_CURVATURE_GRID = (.25, .5, 1., 2., 4.)
BETA_SOURCE_DOI = '10.1016/0168-1923(95)02236-Q'


def _cardinals():
    return tuple(float(CARDINAL[key]) for key in ['base_temperature', 'optimal_temperature', 'maximum_temperature'])
