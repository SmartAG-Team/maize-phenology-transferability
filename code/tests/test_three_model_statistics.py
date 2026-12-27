"""The selected family changes ranges and bootstrap families, not predictions."""
import numpy as np
import pandas as pd
import pytest

from research.earths_future_revision import three_model_statistics as tm
from research.earths_future_revision import regional_statistics as rs


def _records():
    # Unequal sequence counts make equal-location weighting observable.
    rows = []
    for u, location, start in [(1, 'a', 10.), (2, 'a', 20.), (3, 'b', 40.)]:
        for family, shift, duration, hot in [('T', -2., 5., 1.),
                ('nonlinear_T', 0., 8., 2.), ('residual_MLP', 3., 6., 4.)]:
            rows.append(dict(u=u, location_id=location, en_zone='ATC', family=family,
                source='s', latitude=50., longitude=8., start_d=start+shift,
                end_d=start+shift+duration, duration_d=duration, hot_30_d=hot))
    return pd.DataFrame(rows)


def test_three_model_summary_equal_locations_and_selected_ranges():
    out = tm.summarize_historical(_records())
    beta = out['regional_means'].query("en_zone=='all' and family=='nonlinear_T'").iloc[0]
    assert beta.start_d == 27.5  # ((10+20)/2 +40)/2; not record-weighted.
    spread = out['regional_spread'].query("en_zone=='all' and metric=='hot_30_d'").set_index('ensemble')
    assert spread.loc['three_models', 'mean_sequence_range_d'] == 3.
    assert spread.loc['beta_pair', 'mean_sequence_range_d'] == 2.
    assert set(out['regional_means'].family) == set(tm.FAMILIES)
    assert np.all(out['location_model_ranges'].range_d == 3.)
    assert np.all(out['location_model_ranges'].mlp_minus_beta_d == 2.)


def test_complete_selected_panels_are_required():
    with pytest.raises(ValueError, match='all three'):
        tm.summarize_historical(_records().iloc[:-1])
    with pytest.raises(ValueError, match='Duplicate'):
        tm.summarize_historical(pd.concat([_records(), _records().iloc[:1]]))


def test_wide_and_long_selectors_retain_only_selected_model_fields():
    frame = pd.DataFrame({'family': ['T', 'nonlinear_T', 'residual_MLP', 'extra_model'],
        'T_error_days': [1]*4, 'extra_model_error_days': [2]*4,
        'residual_MLP__start_d': [3]*4, 'extra_model__start_d': [4]*4,
        'residual_MLP_exposure_error_days': [2]*4, 'extra_model_exposure_days': [2]*4,
        'observed_start': [5]*4, 'u': [1, 2, 3, 4]})
    out = tm.select_models(frame)
    assert len(out) == 3
    assert set(out.columns) == {'family', 'T_error_days', 'residual_MLP__start_d',
        'residual_MLP_exposure_error_days', 'observed_start', 'u'}


def test_contribution_summary_uses_three_pairs_and_one_beta_pair():
    rows = []
    for family0, family1, magnitude in [('T', 'nonlinear_T', 1.),
            ('T', 'residual_MLP', 2.), ('nonlinear_T', 'residual_MLP', 9.),
            ('nonlinear_T', 'extra_model', 1000.)]:
        row = dict(u=1, protocol='model_spread', threshold_c=30, family0=family0, family1=family1)
        row.update({key: magnitude for key in tm.original_timing.METRICS})
        rows.append(row)
    metadata = pd.DataFrame(dict(u=[1], location_id=['a'], weather_cell=['x'], en_zone=['ATC']))
    out = tm.contribution_summary(pd.DataFrame(rows), metadata, replicates=10)
    values = out.query("en_zone=='all' and metric=='abs_duration'").set_index('ensemble')
    assert values.loc['three_models', 'value'] == 4.
    assert values.loc['beta_pair', 'value'] == 9.
    assert values.loc['three_models', 'comparisons_per_sequence'] == 3
    assert values.loc['beta_pair', 'comparisons_per_sequence'] == 1


def test_selected_max_deviation_family_recalculates_critical_value():
    point = np.zeros(3)
    draws = np.array([[-1., -1., -10.], [-1., 1., 0.], [1., -1., 0.], [1., 1., 0.]])
    full = rs.simultaneous_bands(point, draws)
    selected = rs.simultaneous_bands(point[:2], draws[:, :2])
    assert selected['family_size'] == 2
    assert selected['critical'] < full['critical']


def test_recorded_summary_averages_three_selected_models():
    rows = []
    for family, magnitude in [('T', 10.), ('nonlinear_T', 2.), ('residual_MLP', 6.)]:
        row = dict(u=1, protocol='spatial', threshold_c=30,
            family0='recorded', family1=family)
        row.update({key: magnitude for key in tm.original_timing.METRICS})
        rows.append(row)
    metadata = pd.DataFrame(dict(u=[1], location_id=['a'], weather_cell=['x'], en_zone=['ATC']))
    out = tm.contribution_summary(pd.DataFrame(rows), metadata, replicates=10)
    values = out.query("en_zone=='all' and metric=='abs_duration'").set_index('ensemble')
    assert values.loc['three_models', 'value'] == 6.
    assert values.loc['beta_pair', 'value'] == 4.
    assert values.loc['three_models', 'comparisons_per_sequence'] == 3
    assert values.loc['beta_pair', 'comparisons_per_sequence'] == 2
