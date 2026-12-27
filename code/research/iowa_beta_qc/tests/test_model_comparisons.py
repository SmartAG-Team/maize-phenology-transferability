"""Paired model contrasts preserve shared support, signs and cluster dependence."""

import numpy as np

import pandas as pd

from research.iowa_beta_qc.day_metrics import model_comparisons

from simulation.calibration import FAMILIES

def test_contrasts_use_absolute_errors_before_difference_and_shared_support():
    frame = pd.DataFrame(dict(protocol='spatial', weather_cell=['a', 'a', 'b', 'c'],
        common_finite=[True, True, True, False]))
    for family in FAMILIES:
        frame[family + '_error_days'] = [1., -1., 6., 1000.]
    frame['residual_MLP_error_days'] = [-2., 2., 2., 0.]
    frame.loc[3, 'thermal_transformer_error_days'] = np.nan
    result = model_comparisons(frame, replicates=2000)
    assert len(result) == 8
    assert result.observations.eq(3).all() and result.locations.eq(2).all()
    assert result.baseline.eq('residual_MLP').all()
    mae = result[result.metric.eq('mae_days')]
    bias = result[result.metric.eq('bias_days')]
    np.testing.assert_allclose(mae.value, 2/3)
    np.testing.assert_allclose(bias.value, 4/3)
    np.testing.assert_allclose(mae.low, -1.)
    np.testing.assert_allclose(mae.high, 4.)
    # All family estimates use the same weather-cell draws.
    assert len(mae[['value', 'low', 'high']].drop_duplicates()) == 1
    assert result.equals(model_comparisons(frame, replicates=2000))

def test_identical_predictions_have_exact_zero_paired_interval_despite_uncertainty():
    frame = pd.DataFrame(dict(protocol='random', weather_cell=['a', 'b', 'c'], common_finite=True))
    for family in FAMILIES:
        frame[family + '_error_days'] = [-15., 0., 30.]
    result = model_comparisons(frame, replicates=1000)
    np.testing.assert_array_equal(result[['value', 'low', 'high']], 0.)

def test_parallel_protocol_bootstraps_equal_serial_results_exactly():
    from concurrent.futures import ThreadPoolExecutor
    from research.iowa_beta_qc.day_metrics import _protocol_scores
    tasks = []
    for protocol in ['random', 'spatial']:
        frame = pd.DataFrame(dict(protocol=protocol, weather_cell=['a', 'a', 'b'],
            source=['DWD', 'C2D2', 'DWD'], stage_index=[0, 1, 16],
            en_zone=['ATN', 'ATN', 'CON'], common_finite=True))
        for index, family in enumerate(FAMILIES):
            frame[family + '_error_days'] = np.array([-15., 1., 10.]) + index
            frame[family + '_date_available'] = True
            frame[family + '_window_available'] = True
        tasks.append((protocol, frame, 200))
    serial = [_protocol_scores(task) for task in tasks]
    with ThreadPoolExecutor(max_workers=2) as executor:
        parallel = list(executor.map(_protocol_scores, tasks))
    assert parallel == serial
