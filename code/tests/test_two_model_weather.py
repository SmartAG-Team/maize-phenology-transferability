"""Weather grouping must preserve the paired validation estimand."""
import numpy as np
import pandas as pd
import pytest


def test_temperature_uses_only_the_declared_days_and_temperature_channels():
    from research.earths_future_revision.two_model_weather import seasonal_temperature
    raw = np.array([[[5., 15., 999.], [15., 25., 999.], [90., 110., 999.]]])
    assert seasonal_temperature(raw, np.array([3]), days=2).tolist() == [15.]
    with pytest.raises(ValueError, match='complete'):
        seasonal_temperature(raw, np.array([1]), days=2)


def test_temperature_groups_apply_identical_cutoffs_at_boundaries():
    from research.earths_future_revision.two_model_weather import temperature_groups
    got = temperature_groups(np.array([14., 15., 19., 20., 21.]), [15., 20.])
    assert got.tolist() == [0, 1, 1, 2, 2]
    with pytest.raises(ValueError, match='finite'):
        temperature_groups(np.array([np.nan]), [15., 20.])


def test_exposure_subgroups_average_sequences_before_weighting_locations():
    from research.earths_future_revision.two_model_weather import joint_weather_scores
    q = pd.DataFrame(dict(location_id=['a', 'a', 'b'], weather_cell=['a', 'a', 'b'],
                          condition=[0, 0, 0], T_error_days=[0., 10., 2.],
                          linear_MLP_error_days=[0., 0., 0.]))
    scores, _ = joint_weather_scores(q, equal_location=True, replicates=0)
    assert scores.iloc[0].linear_mae_d == 3.5
    assert scores.iloc[0].sequences == 3
    scores, _ = joint_weather_scores(q, equal_location=False, replicates=0)
    assert scores.iloc[0].linear_mae_d == 4.


def test_warm_cool_contrast_preserves_shared_cells_in_every_bootstrap_draw():
    from research.earths_future_revision.two_model_weather import joint_weather_scores
    q = pd.DataFrame(dict(location_id=['a', 'b', 'a', 'b'],
                          weather_cell=['a', 'b', 'a', 'b'], condition=[0, 0, 2, 2],
                          T_error_days=[2., 8., 5., 11.], linear_MLP_error_days=[1., 1., 1., 1.]))
    scores, contrast = joint_weather_scores(q, equal_location=True, replicates=400, seed=7)
    assert scores.loc[scores.condition.eq(0), 'gain_d'].item() == 4.
    assert scores.loc[scores.condition.eq(2), 'gain_d'].item() == 7.
    assert contrast['value'] == 3.
    assert contrast['low'] == 3.
    assert contrast['high'] == 3.


def test_weather_scores_reject_unpaired_nonfinite_errors():
    from research.earths_future_revision.two_model_weather import joint_weather_scores
    q = pd.DataFrame(dict(location_id=['a'], weather_cell=['a'], condition=[0],
                          T_error_days=[1.], linear_MLP_error_days=[np.nan]))
    with pytest.raises(ValueError, match='finite'):
        joint_weather_scores(q, equal_location=True, replicates=0)


def test_phenology_support_keeps_records_distinct_from_growing_sequences():
    from research.earths_future_revision.two_model_weather import joint_weather_scores
    q = pd.DataFrame(dict(u=[1, 1, 2], location_id=['a', 'a', 'b'],
                          weather_cell=['a', 'a', 'b'], condition=[0, 0, 0],
                          T_error_days=[1., 3., 2.], linear_MLP_error_days=[0., 0., 0.]))
    scores, _ = joint_weather_scores(q, equal_location=False, replicates=0)
    assert scores.iloc[0].sequences == 2
    assert scores.iloc[0].observations == 3
