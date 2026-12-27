"""Temperature responses shared by prediction and calibration."""
from .linear_thermal.model import ocm_rate
from .beta_thermal.model import beta_rate
from .common.thermal import thermal_rate, response_metadata
from .common.reference import OCM_TEMPLATE, CARDINAL, CONFIG, BETA_CURVATURE_GRID, BETA_SOURCE_DOI
linear_rate = ocm_rate
