"""Publication prose for the verified analyses; numerical schemas remain unchanged."""

import re

from .terminology import paper_language

HEADINGS = {
    '3.1. Model gains depend on the thermal comparator and prediction setting':
        '3.1. Thermal-response formulation, calibration strategy and predictive performance',
    '3.2. Pooled gains conceal differences in observation constraints':
        '3.2. Effects of observation type and stage-interval width on MAE',
    '3.3. Better calendar alignment does not ensure better window length or weather exposure':
        '3.3. Development-window timing, duration and weather exposure',
    '4.1. The comparator determines the meaning of added model flexibility':
        '4.1. Effects of thermal formulation and conditional corrections',
    '4.2. Observation constraints change what lower MAE establishes':
        '4.2. Interpretation of errors from different observation types',
    '4.3. Validation must follow the agricultural assessment':
        '4.3. Implications for weather-exposure and climate-response assessment',
    'S4. Model structures, calibration and source-only selection':
        'S4. Model structures, calibration and internal model selection',
    'S7. Reproduction records': 'S7. Reproducibility records',
}

def prose(text):
    """Normalize explanatory text without changing data identifiers or equations."""
    text = paper_language(text)
    if text in HEADINGS:
        return HEADINGS[text]
    pairs = [
        ('joint joint calibration loss', 'joint calibration loss'),
        ('source-only random-group validation', 'internal validation on randomly selected calibration groups'),
        ('Source-validation optimization budgets for', 'Numbers of optimization iterations selected by internal validation for'),
        ('source-only selection histories', 'internal model-selection histories'),
        ('source-validation histories', 'internal validation histories'),
        ('source improvements', 'improvements in internal validation'),
        ('Source-only validation', 'Internal validation'),
        ('source-only validation', 'internal validation'),
        ('source-only beta-curvature selection', 'beta-curvature selection within the calibration data'),
        ('source-selected curvature', 'curvature selected within the calibration data'),
        ('source-only calibration updates', 'calibration iterations using calibration observations only'),
        ('source-fitted', 'calibration-fitted'),
        ('source nearest-other-location distances', 'nearest-neighbour distances among calibration locations'),
        ('nearest source location', 'nearest calibration location'),
        ('single source location', 'single calibration location'),
        ('source-date thermal times', 'thermal times at observed dates in the calibration data'),
        ('nonlinear teacher groups', 'cross-fitting groups for the beta thermal model'),
        ('three disjoint-group teachers', 'three-fold groupwise cross-fitting of beta thermal'),
        ('point-growth stage assessment record', 'growth stage assessment record'),
        ('linear-rate backbone', 'linear thermal response'),
        ('Spatial-test MAE', 'MAE under spatial validation'),
        ('Spatial-test bias', 'Bias under spatial validation'),
        ('absolute spatial MAE and bias maps', 'maps of absolute MAE and signed bias under spatial validation'),
        ('spatial stage-wise MAE', 'stage-specific MAE under spatial validation'),
        ('spatial stage-wise bias', 'stage-specific bias under spatial validation'),
        ('lower pooled stage MAE', 'lower pooled MAE'),
        ('spatial exposure MAE', 'exposure MAE under spatial validation'),
        ('spatial MAE', 'MAE under spatial validation'),
        ('Spatial MAE', 'MAE under spatial validation'),
        ('unobserved onset error', 'error in an unobserved stage-arrival date'),
        ('unobserved onset date', 'unobserved stage-arrival date'),
        ('unobserved onset or', 'unobserved stage-arrival date or'),
        ('whole-weather-cell', 'weather-grid-cell'),
        ('Whole-weather-cell', 'Weather-grid-cell'),
        ('weather-cell', 'weather-grid-cell'),
        ('weather cells', 'weather grid cells'),
        ('weather cell', 'weather grid cell'),
        ('weather-grid-grid', 'weather-grid'),
        ('common finite test records', 'test records with finite predictions from all compared models'),
        ('common finite spatial-test records', 'spatial-test records with finite predictions from all compared models'),
        ('common-finite support', 'set of records with finite predictions from all compared models'),
        ('common finite records', 'records with finite predictions from all compared models'),
        ('common finite observations', 'observations with finite predictions from all compared models'),
        ('common-record cohort', 'cohort shared by the compared models'),
        ('jointly calibrated protocol–fold bundle', 'jointly calibrated model for a validation protocol and fold'),
        ('The MLP comparator is frozen', 'The fitted MLP parameters remain fixed'),
        ('frozen-MLP-minus-partial-pooling', 'MLP-minus-partial-pooling'),
        ('finite calibration budgets', 'finite numbers of calibration iterations'),
        ('budget-extension rules', 'rules for extending optimization'),
        ('calibration-only validation', 'internal validation within the calibration data'),
        ('calibration validation', 'internal validation'),
        ('source records only', 'calibration records only'),
        ('eligible source records', 'eligible calibration records'),
        ('25-km source buffer', '25-km calibration exclusion buffer'),
        ('nearby source cells', 'nearby calibration cells'),
        ('final-source weather cells', 'weather grid cells used for final calibration'),
        ('in-weather boundaries', 'boundaries within the available weather period'),
        ('preweather', 'preliminary'),
        ('Preweather', 'Preliminary'),
        ('day366', 'day 366'),
        ('fully finite schedules', 'schedules with finite predictions for all stages'),
        ('dated occurrences', 'stage-arrival dates'),
        ('Dated occurrences', 'Stage-arrival dates'),
        ('95% interval', '95% confidence interval'),
    ]
    for old, new in pairs:
        text = text.replace(old, new)
    text = re.sub(r'(?<=\d) days\b', ' d', text)
    return text

def nested(value):
    if isinstance(value, str): return prose(value)
    if isinstance(value, (list, tuple)): return [nested(item) for item in value]
    if isinstance(value, dict): return {key: nested(item) for key, item in value.items()}
    return value

def caption(text):
    text = prose(text)
    return text.replace(
        'Initial budgets extend through 640, 1,280 and 2,560 updates when the maximum candidate improves availability or improves selection loss by more than 0.001 at unchanged availability. The 2,560-update cap can leave continuing improvements in internal validation unresolved.',
        'The iteration limit extends to 640, 1,280 and 2,560 when the candidate at the current limit improves prediction availability or reduces validation loss by more than 0.001 at unchanged availability. Optimization is capped at 2,560 iterations, even if internal-validation performance continues to improve.')
