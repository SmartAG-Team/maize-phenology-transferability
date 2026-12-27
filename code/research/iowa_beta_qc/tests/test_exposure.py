"""Independent arithmetic and eligibility checks for reproductive exposure."""

import importlib

import importlib.util

import numpy as np

import pandas as pd

import pytest

from research.iowa_beta_qc import STAGES

from simulation.calibration import FAMILIES

@pytest.fixture
def exposure():
    # A missing implementation is an explicit failing assertion in the red run.
    assert importlib.util.find_spec('research.iowa_beta_qc.exposure') is not None
    return importlib.import_module('research.iowa_beta_qc.exposure')

def test_fractional_overlap_respects_left_closed_right_open_threshold(exposure):
    # [0.5, 2) contains half of hot day zero and all of day one; day two
    # is excluded even though it is also hot. Equality to 30 is included.
    value = exposure.integrate_windows(np.array([[30., 20., 40.]]), [.5], [2.], [30])
    np.testing.assert_allclose(value['hot_30'], [.5])
    np.testing.assert_allclose(value['duration'], [1.5])
    np.testing.assert_allclose(value['mean_tmax'], [70 / 3])

def test_empty_window_does_not_invent_temperature_or_exposure(exposure):
    value = exposure.integrate_windows(np.array([[35., 36.]]), [1.], [1.], [30])
    assert value['hot_30'][0] == 0 and value['duration'][0] == 0
    assert np.isnan(value['mean_tmax'][0])

@pytest.mark.parametrize('start,end', [(2, 1), (-1, 1), (0, 4), (np.nan, 2)])
def test_invalid_window_is_rejected_without_clipping(exposure, start, end):
    with pytest.raises(ValueError, match='window'):
        exposure.integrate_windows(np.array([[30., 30., 30.]]), [start], [end], [30])

def test_only_dwd_recorded_onsets_define_observed_window(exposure):
    frame = pd.DataFrame(dict(u=[0, 0, 1, 1, 2], source=['DWD', 'DWD', 'C2D2', 'C2D2', 'DWD'],
        stage=['R1', 'R3', 'R1', 'R3', 'R1'], elapsed_days=[10, 20, 12, 22, 15],
        observation_role=['stage_onset_date'] * 2 + ['stage_at_visit'] * 2 + ['stage_onset_date']))
    observed = exposure.observed_windows(frame)
    assert list(observed.index) == [0]
    assert observed.loc[0, 'observed_start'] == 10 and observed.loc[0, 'observed_end'] == 20

def test_provider_onset_inversion_stops_analysis(exposure):
    frame = pd.DataFrame(dict(u=[0, 0], source=['DWD'] * 2, stage=['R1', 'R3'],
        elapsed_days=[20, 10], observation_role=['stage_onset_date'] * 2))
    with pytest.raises(ValueError, match='observed R1.*R3'):
        exposure.observed_windows(frame)

def test_zero_length_observed_provider_interval_is_ineligible_without_repair(exposure):
    frame = pd.DataFrame(dict(u=[0, 0, 1, 1], source=['DWD'] * 4,
        stage=['R1', 'R3', 'R1', 'R3'], elapsed_days=[20, 20, 10, 25],
        observation_role=['stage_onset_date'] * 4))
    observed = exposure.observed_windows(frame)
    assert list(observed.index) == [1]
    assert observed.loc[1, 'observed_start'] == 10 and observed.loc[1, 'observed_end'] == 25

def test_common_support_excludes_one_invalid_family_for_every_comparison(exposure):
    arrays = {family: np.tile(np.arange(len(STAGES), dtype=float), (3, 1)) for family in FAMILIES}
    arrays[FAMILIES[-1]][1, STAGES.index('R3')] = np.nan
    arrays[FAMILIES[0]][2, STAGES.index('R3')] = arrays[FAMILIES[0]][2, STAGES.index('R1')]
    common, availability = exposure.common_windows(arrays, 367)
    np.testing.assert_array_equal(common, [True, False, False])
    assert availability[FAMILIES[-1]].tolist() == [True, False, True]

def test_exposure_bias_is_simulated_minus_observed_and_paired_mae_is_shared(exposure):
    frame = pd.DataFrame(dict(weather_cell=['a', 'a', 'b']))
    errors = np.array([[2., -1.], [-2., 1.], [5., 0.]])
    scores = exposure.score_errors(frame, errors, ['beta', 'mlp'], replicates=0)
    indexed = scores.set_index(['family', 'metric'])
    assert indexed.loc[('beta', 'exposure_bias_days'), 'value'] == 5 / 3
    assert indexed.loc[('mlp', 'exposure_bias_days'), 'value'] == 0
    assert indexed.loc[('mlp_minus_beta', 'paired_exposure_mae_days'), 'value'] == -7 / 3
    assert scores.observations.eq(3).all()

def test_bootstrap_resamples_whole_weather_cells(exposure):
    frame = pd.DataFrame(dict(weather_cell=['a', 'a', 'b']))
    errors = np.array([[0., 1.], [0., 1.], [9., 2.]])
    scores = exposure.score_errors(frame, errors, ['beta', 'mlp'], replicates=2000)
    beta = scores.query("family == 'beta' and metric == 'exposure_mae_days'").iloc[0]
    assert beta['value'] == 3 and beta.low == 0 and beta.high == 9
    assert beta.locations == 2

def test_raw_weather_checksum_mismatch_is_rejected(exposure, tmp_path):
    target = tmp_path / 'native_inputs.npz'
    np.savez(target, raw=np.zeros((1, 2, 3)), lengths=[2])
    with pytest.raises(ValueError, match='weather checksum'):
        exposure.verified_weather(target, 'not-the-sha256')

def test_saved_boundaries_retain_archived_float32_values_for_independent_integration(exposure, tmp_path):
    target = tmp_path / 'exposure.csv.gz'
    archived = np.array([80.55921173095703, 104.5176773071289], dtype=np.float32)
    exposure.write_plot_data(target, pd.DataFrame(dict(boundary=archived)))
    restored = pd.read_csv(target).boundary.to_numpy()
    np.testing.assert_array_equal(restored, archived.astype(np.float64))
