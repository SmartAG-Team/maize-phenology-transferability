"""Numerical safeguards for matched SSP comparisons and heat-window integration."""
import numpy as np
import pytest

from research.earths_future_revision import climate


def test_fractional_heat_exposure_keeps_unresolved_arrival_missing():
    temperature = np.array([[29., 31., 35., 20.]] * 3)
    result = climate.fractional_heat(temperature, np.array([.5, np.nan, 1.]),
                                    np.array([2.5, 3., 1.]), (30., 35.))
    np.testing.assert_allclose(result[0], [1.5, .5])
    assert np.isnan(result[1:]).all()


def test_fractional_heat_rejects_windows_outside_available_weather():
    temperature = np.array([[31., 32.]])
    result = climate.fractional_heat(temperature, np.array([0.]), np.array([2.1]), (30.,))
    assert np.isnan(result).all()


def test_factorial_components_reconstruct_nonadditive_finite_ensemble():
    x = np.array([[1., 2., 5.], [2., 3., 7.]])
    result = climate.factorial_components(x)
    assert result['total_ss'] > 0
    assert result['interaction_ss'] > 0
    assert result['gcm_ss'] + result['phenology_ss'] + result['interaction_ss'] == pytest.approx(result['total_ss'])
    assert sum(result[k] for k in ['gcm_share', 'phenology_share', 'interaction_share']) == pytest.approx(1.)


def test_factorial_components_rejects_missing_factor_cells():
    with pytest.raises(ValueError, match='finite'):
        climate.factorial_components(np.array([[1., np.nan], [2., 3.]]))


def test_matched_support_excludes_any_missing_year_without_discarding_other_pairs():
    x = np.ones((2, 3, 4, 3, 3, 2))
    x[0, 0, 0, 1, 0, 1] = np.nan
    support = climate.complete_support(x)
    assert support.shape == (3, 3)
    np.testing.assert_array_equal(support[:, 0], [True, False, True])
    assert support[:, [1, 2]].all()
    assert np.logical_and.reduce(support[:, [0, 1]], axis=1).sum() == 2
    assert np.logical_and.reduce(support[:, [1, 2]], axis=1).sum() == 3


def test_period_change_uses_separate_year_means_not_year_pairing():
    x = np.zeros((1, 3, 2, 2, 1, 2))
    x[:, 0, :, :, :, 0] = 10
    x[:, 0, :, :, :, 1] = 30
    x[:, 1, :, :, :, 0] = 8
    x[:, 1, :, :, :, 1] = 25
    x[:, 2, :, :, :, 0] = 7
    x[:, 2, :, :, :, 1] = 24
    x[0, 0, 1, 1, 0, 1] = np.nan
    result = climate.period_changes(x)
    np.testing.assert_allclose(result[0, 0, 0, 0], [-5., -3.])
    assert np.isnan(result[0, :, 1, 0]).all()


def test_maturity_screen_distinguishes_missing_from_after_endpoint():
    result = climate.maturity_screen(np.array([100., 201., np.nan]), np.array([200., 200., 200.]))
    np.testing.assert_array_equal(result, [1, 2, 0])


def test_season_endpoint_ignores_spring_freeze_and_caps_at_calendar_year():
    tmin = np.full((2, 367), 10.)
    tmin[:, 3] = -5.
    tmin[0, 200] = -3.
    result = climate.season_endpoint(tmin, np.array([100, 100]), 2001, threshold=-2.2)
    np.testing.assert_allclose(result, [200., 266.])


def test_family_pathway_changes_keep_gcm_axis_and_ignore_other_pathway_missingness():
    x = np.zeros((5, 3, 2, 3, 2, 2))
    for g in range(5):
        x[g, 0, :, :, :, :] = [10., 30.]
        x[g, 1, :, :, :, :] = [9. - g, 25. - g]
    x[:, 2] = np.nan
    result = climate.family_pathway_changes(x, 0, 1)
    assert result.shape == (5, 3, 2)
    np.testing.assert_allclose(result[:, 0, 0], [-5., -6., -7., -8., -9.])
    np.testing.assert_allclose(result[:, 0, 1], [-4.] * 5)


def test_ensemble_matrix_averages_locations_while_retaining_gcm_and_model_axes():
    x = np.zeros((5, 2, 3, 4, 2))
    for g in range(5):
        for s in range(3):
            for f in range(4):
                x[g, 1, s, f, 1] = 100 * g + 10 * s + f
    matrix = climate.ensemble_matrix(x, 1, 1, np.array([True, False, True]))
    assert matrix.shape == (5, 4)
    np.testing.assert_allclose(matrix[:, 0], [10., 110., 210., 310., 410.])
    np.testing.assert_allclose(matrix[0], [10., 11., 12., 13.])


def test_beta_variant_uses_each_locations_held_out_fold_parameters():
    import pandas as pd
    raw = np.zeros((2, 200, 3), np.float32)
    raw[:, :, :2] = 20.
    sites = pd.DataFrame({'case': ['a', 'b']})
    a = dict(kind='thermal', response='beta', curvature=1., thresholds=np.arange(1, 18) * 50.)
    b = dict(a, thresholds=np.arange(1, 18) * 100.)
    answer = climate.beta_variant_schedules(raw, sites, {'a': a, 'b': b})
    assert answer.shape == (2, 17)
    np.testing.assert_allclose(answer[1] + 1., 2 * (answer[0] + 1.), rtol=1e-5)
    with pytest.raises(ValueError, match='fold'):
        climate.beta_variant_schedules(raw, sites, {'a': a})


def test_expanded_beta_cache_invalidates_every_upstream_dependency(tmp_path):
    from research.earths_future_revision import climate_beta
    dependencies = {}
    for name in ['sites', 'weather', 'fold_parameters', 'original_prediction', 'numerical_code']:
        path = tmp_path / name
        path.write_text(name + ':original')
        dependencies[name] = path
    target = tmp_path / 'annual.npz'
    target.write_bytes(b'unchanged-computed-array')
    identity = climate_beta.cache_identity(dependencies, 'ACCESS-CM2', 'historical', 1995)
    receipt = dict(complete=True, cache_identity=identity, sha256=climate.sha(target))
    assert climate_beta.cache_reusable(target, receipt, identity)
    for name, path in dependencies.items():
        original = path.read_bytes()
        path.write_bytes(original + b'-changed')
        changed = climate_beta.cache_identity(dependencies, 'ACCESS-CM2', 'historical', 1995)
        assert not climate_beta.cache_reusable(target, receipt, changed), name
        path.write_bytes(original)
    assert not climate_beta.cache_reusable(target, receipt,
        climate_beta.cache_identity(dependencies, 'ACCESS-CM2', 'ssp585', 2041))
    target.write_bytes(b'tampered-computed-array')
    assert not climate_beta.cache_reusable(target, receipt, identity)


def test_expanded_beta_cache_rejects_legacy_receipts_without_dependency_identity(tmp_path):
    from research.earths_future_revision import climate_beta
    target = tmp_path / 'annual.npz'
    target.write_bytes(b'array')
    assert not climate_beta.cache_reusable(target,
        dict(complete=True, parameters_sha256='same', sha256=climate.sha(target)), {'schema': 'new'})
