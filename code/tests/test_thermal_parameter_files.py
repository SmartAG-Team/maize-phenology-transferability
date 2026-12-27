"""Readable fitted thermal parameters stored with their model implementations."""
import importlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT = 'iowa_beta_qc_20261029'
CASE = 'spatial_f0_w0.25'


@pytest.mark.parametrize('family,folder', [('T', 'linear_thermal'), ('nonlinear_T', 'beta_thermal')])
def test_model_folder_contains_all_actual_calibrated_parameter_sets(family, folder):
    from model.api import load
    from model.common.schema import STAGES
    from simulation.runner import design
    path = ROOT / 'model' / folder / 'parameters.json'
    assert path.is_file(), path
    data = json.loads(path.read_text())
    assert data['family'] == family and data['stage_order'] == list(STAGES)
    assert data['threshold_unit'] == 'equivalent_degree_days'
    cases = data['experiments'][EXPERIMENT]
    assert set(cases) == {case.name for case in design()}
    for case, record in cases.items():
        checkpoint = load(path.parent / record['checkpoint'])
        actual = checkpoint.bundle['models'][family]
        fitted = record['parameters']
        assert set(fitted['thresholds']) == set(STAGES)
        np.testing.assert_array_equal([fitted['thresholds'][stage] for stage in STAGES], actual['thresholds'])
        assert fitted['curvature'] == actual['curvature']
        assert fitted['calibration_updates'] == actual['calibration_updates']
        assert record['source_bundle_sha256']


@pytest.mark.parametrize('family,folder', [('T', 'linear_thermal'), ('nonlinear_T', 'beta_thermal')])
def test_readable_parameters_predict_identically_to_fitted_checkpoints(family, folder):
    from model.api import load, predict
    module = importlib.import_module('model.' + folder + '.model')
    parameters = module.load_parameters(CASE)
    checkpoint = load(ROOT / 'model' / folder / 'weights' / EXPERIMENT / CASE / 'model.json')
    assert parameters['thresholds'].dtype == checkpoint.bundle['models'][family]['thresholds'].dtype
    raw = np.full((2, 367, 3), 12., np.float32)
    raw[1, :, :2] = 24.
    lengths = np.array([367, 367])
    context = np.zeros((2, 5), np.float32)
    units = pd.DataFrame(dict(u=[0, 1]))
    actual = module.predict(parameters, raw, lengths, context, units, [0, 1])
    expected = predict(checkpoint, raw, lengths, context, units, [0, 1])
    assert np.isfinite(actual).any()
    np.testing.assert_array_equal(actual, expected)


def test_future_exports_write_readable_thermal_parameters_and_remain_idempotent(tmp_path):
    from simulation.checkpoints import export_bundle
    from model.beta_thermal.model import load_parameters
    source = ROOT / 'data/simulation_results' / EXPERIMENT / 'fits' / CASE / 'bundle.pkl'
    export_bundle(source, model_root=tmp_path, experiment='test')
    path = tmp_path / 'beta_thermal/parameters.json'
    assert path.is_file()
    parameters = load_parameters(CASE, experiment='test', path=path)
    assert parameters['response'] == 'beta'
    assert parameters['thresholds'].shape == (17,)
    before = path.read_bytes(), path.stat().st_mtime_ns
    export_bundle(source, model_root=tmp_path, experiment='test')
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before
    with pytest.raises(ValueError, match='case'):
        load_parameters('unknown_case', experiment='test', path=path)
