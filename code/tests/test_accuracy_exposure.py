"""Hand-counted pairing, weighting and joint uncertainty checks."""
import numpy as np
import pandas as pd
import pytest

FAMILIES = ['T', 'nonlinear_T', 'residual_RF', 'residual_MLP', 'thermal_transformer']


def module():
    from research.earths_future_revision import accuracy_exposure
    return accuracy_exposure


def fixture_records():
    records = pd.DataFrame(dict(u=[0, 1, 2], protocol='spatial', threshold_c=30,
        source='DWD', weather_cell=['a', 'a', 'b'], en_zone='CON',
        observed_start=10., observed_end=20.))
    for family in FAMILIES:
        records[family + '_start'] = [13., 13., 13.]
        records[family + '_end'] = [25., 25., 25.]
        records[family + '_exposure_error_days'] = [-4., -4., -4.]
        records[family + '_window_available'] = True
    records['residual_RF_start'] = [11., 9., 14.]
    records['residual_RF_end'] = [22., 20., 25.]
    records['residual_RF_exposure_error_days'] = [-1., 2., -5.]
    units = pd.DataFrame(dict(u=[0, 1, 2], source='DWD',
        latitude=[50., 50., 51.], longitude=10., weather_cell=['a', 'a', 'b'], en_zone='CON'))
    return records, units


def test_gains_are_beta_minus_model_absolute_errors_on_recorded_windows():
    m = module()
    q, support = m.paired_gains(*fixture_records())
    np.testing.assert_allclose(q['residual_RF__flowering_gain_days'], [2., 2., -1.])
    # Beta duration error is +2; RF duration errors are +1, +1, +1.
    np.testing.assert_allclose(q['residual_RF__duration_gain_days'], [1., 1., 1.])
    np.testing.assert_allclose(q['residual_RF__exposure_gain_days'], [3., 2., -1.])
    assert support.iloc[0].common_sequences == 3


def test_missing_one_model_outcome_removes_same_row_from_every_gain():
    m = module()
    records, units = fixture_records()
    records.loc[1, 'T_exposure_error_days'] = np.nan
    records.loc[2, 'thermal_transformer_start'] = np.inf
    q, support = m.paired_gains(records, units)
    assert q.u.tolist() == [0]
    assert np.isfinite(q[m.GAIN_COLUMNS].to_numpy()).all()
    assert support.iloc[0].eligible_sequences == 3
    assert support.iloc[0].common_sequences == 1
    assert support.iloc[0].excluded_sequences == 2


def test_source_weather_identity_must_match_units():
    m = module()
    records, units = fixture_records()
    units.loc[0, 'source'] = 'C2D2'
    with pytest.raises(ValueError, match='identity'):
        m.paired_gains(records, units)


def test_location_means_do_not_weight_locations_by_sequence_count():
    m = module()
    q, _ = m.paired_gains(*fixture_records())
    locations = m.location_gains(q)
    assert sorted(locations.n_sequences) == [1, 2]
    # Equal location RF flowering gain is (2 + -1)/2 = .5,
    # whereas treating the three sequences as independent gives 1.
    assert locations['residual_RF__flowering_gain_days'].mean() == .5
    assert locations['residual_RF__exposure_gain_days'].mean() == .75


def test_quadrants_and_exact_axis_ties_partition_all_locations():
    m = module()
    x = np.array([1., 1., -1., -1., 0., 0., 1., -1., 0.])
    y = np.array([1., -1., 1., -1., 1., -1., 0., 0., 0.])
    labels = m.quadrant_labels(x, y)
    assert labels.tolist() == list(m.QUADRANTS)
    assert len(set(labels)) == 9
    with pytest.raises(ValueError, match='finite'):
        m.quadrant_labels([np.nan], [0.])


def test_shared_weather_cell_resamples_preserve_all_locations_and_joint_axes():
    m = module()
    frame = pd.DataFrame(dict(weather_cell=['a', 'a', 'b'], en_zone='CON'))
    values = np.array([[1., 2.], [3., 6.], [10., 20.]])
    point, draws = m.shared_cell_bootstrap(frame, values, replicates=2000, seed=19)
    np.testing.assert_allclose(point, [14./3, 28./3])
    # Only resampling whole cells can give these three possible equal-location means.
    np.testing.assert_allclose(np.unique(draws[:, 0]), [2., 14./3, 10.])
    np.testing.assert_allclose(draws[:, 1], 2 * draws[:, 0])
    _, again = m.shared_cell_bootstrap(frame, values, replicates=2000, seed=19)
    np.testing.assert_array_equal(draws, again)


def test_one_cell_and_all_ties_have_degenerate_intervals_and_correct_support():
    m = module()
    q, _ = m.paired_gains(*fixture_records())
    q.loc[:, m.GAIN_COLUMNS] = 0.
    q.loc[:, 'weather_cell'] = 'one'
    locations = m.location_gains(q)
    joint, quadrants = m.summarize_locations(locations, replicates=200, seed=2)
    assert joint.weather_cells.eq(1).all()
    assert joint.observation_locations.eq(2).all()
    assert joint.sequences.eq(3).all()
    for column in ['phenology_gain_days', 'exposure_gain_days', 'x_low', 'x_high', 'y_low', 'y_high']:
        assert joint[column].eq(0).all()
    both = quadrants[quadrants.quadrant.eq('both_tie')]
    assert both.fraction.eq(1).all() and both.low.eq(1).all() and both.high.eq(1).all()
    assert quadrants.groupby(['protocol', 'threshold_c', 'en_zone', 'family', 'timing_metric']).fraction.sum().eq(1).all()


def test_only_declared_transfer_protocols_enter_common_support():
    m = module()
    records, units = fixture_records()
    unrelated = records.copy().assign(protocol='training')
    q, support = m.paired_gains(pd.concat([records, unrelated], ignore_index=True), units)
    assert set(q.protocol) == {'spatial'}
    assert support.common_sequences.sum() == 3
