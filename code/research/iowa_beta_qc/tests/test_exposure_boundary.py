"""Boundary timing on exactly the units used for the exposure comparison."""

from simulation.provenance import verify_recorded_hash

import importlib

import json

import numpy as np

import pandas as pd

import pytest

from simulation.calibration import FAMILIES

def boundary_frame():
    frame = pd.DataFrame(dict(protocol='spatial', u=range(4), unit=list('ABCD'),
        source='DWD', country='DE', case='spatial_test', weather_cell=['x', 'x', 'y', 'z'],
        common_finite=[True, True, True, False], observed_start=10., observed_end=20.))
    for family in FAMILIES:
        frame[family + '_start'] = [8., 8., 15., 1000.]
        frame[family + '_end'] = [16., 16., 25., 2000.]
    frame['residual_MLP_start'] = [12., 12., 13., -1000.]
    frame['residual_MLP_end'] = [22., 22., 23., -500.]
    return frame

def test_shared_boundary_cohort_keeps_equal_unit_weight_and_signed_paired_bias():
    audit = importlib.import_module('research.iowa_beta_qc.exposure_boundary')
    scores = audit.boundary_scores(boundary_frame(), replicates=2000).set_index(['family', 'metric'])
    assert scores.observations.eq(3).all() and scores.locations.eq(2).all()
    assert scores.loc[('nonlinear_T', 'boundary_mae_days'), 'value'] == pytest.approx(11 / 3)
    assert scores.loc[('nonlinear_T', 'boundary_bias_days'), 'value'] == pytest.approx(-1 / 3)
    assert scores.loc[('residual_MLP', 'boundary_mae_days'), 'value'] == pytest.approx(7 / 3)
    assert scores.loc[('residual_MLP', 'boundary_bias_days'), 'value'] == pytest.approx(7 / 3)
    mae = scores.loc[('mlp_minus_beta', 'paired_boundary_mae_days')]
    bias = scores.loc[('mlp_minus_beta', 'paired_boundary_bias_days')]
    assert mae.value == pytest.approx(-4 / 3) and mae.low == -2 and mae.high == -1
    assert bias.value == pytest.approx(8 / 3) and bias.low == -2 and bias.high == 5

def test_duplicate_protocol_unit_is_rejected_before_any_cohort_filter():
    audit = importlib.import_module('research.iowa_beta_qc.exposure_boundary')
    frame = boundary_frame()
    duplicate = frame.iloc[[0]].assign(common_finite=False)
    with pytest.raises(ValueError, match='protocol.*unit'):
        audit.boundary_scores(pd.concat([frame, duplicate]), replicates=0)
    frame.loc[0, 'nonlinear_T_start'] = np.nan
    with pytest.raises(ValueError, match='common.*finite'):
        audit.boundary_scores(frame, replicates=0)

def test_run_retains_exact_cohort_identity_and_only_adds_requested_outputs(tmp_path):
    from research.iowa_beta_qc.data import sha
    audit = importlib.import_module('research.iowa_beta_qc.exposure_boundary')
    folder = tmp_path / 'analysis'; folder.mkdir()
    frames = [boundary_frame().assign(protocol=protocol, case=protocol + '_test')
              for protocol in ['spatial', 'temporal_2011', 'temporal_2016']]
    path = folder / 'exposure_predictions.csv.gz'
    pd.concat(frames).to_csv(path, index=False)
    frozen = sha(path)
    result = audit.run(tmp_path, replicates=40)
    assert result['complete'] and result['scores'] == 36
    assert verify_recorded_hash(path, frozen)
    assert result['input_sha256'][str(path)] == frozen
    assert all(row['observations'] == 3 and row['weather_cells'] == 2 for row in result['cohorts'])
    assert all(row['unit_ids'] == [0, 1, 2] and row['unit_names'] == ['A', 'B', 'C']
               for row in result['cohorts'])
    assert {p.name for p in folder.iterdir()} == {
        'exposure_predictions.csv.gz', 'exposure_boundary_scores.csv', 'exposure_boundary_summary.json'}
    loaded = json.loads((folder / 'exposure_boundary_summary.json').read_text())
    assert verify_recorded_hash(folder / 'exposure_boundary_scores.csv', loaded['output_sha256']['exposure_boundary_scores.csv'])

def test_opposite_boundary_errors_cancel_bias_without_cancelling_mae():
    audit = importlib.import_module('research.iowa_beta_qc.exposure_boundary')
    frame = boundary_frame().iloc[[0]].copy()
    frame.loc[:, ['nonlinear_T_start', 'nonlinear_T_end']] = [8., 24.]
    frame.loc[:, ['residual_MLP_start', 'residual_MLP_end']] = [12., 18.]
    scores = audit.boundary_scores(frame, replicates=0).set_index(['family', 'metric'])
    assert scores.loc[('nonlinear_T', 'boundary_mae_days'), 'value'] == 3.
    assert scores.loc[('nonlinear_T', 'boundary_bias_days'), 'value'] == 1.
    assert scores.loc[('residual_MLP', 'boundary_mae_days'), 'value'] == 2.
    assert scores.loc[('residual_MLP', 'boundary_bias_days'), 'value'] == 0.
    assert scores.loc[('mlp_minus_beta', 'paired_boundary_mae_days'), 'value'] == -1.
    assert scores.loc[('mlp_minus_beta', 'paired_boundary_bias_days'), 'value'] == -1.
