"""Numerical β response, direct fitting, leakage isolation and portable replay."""

from data_paths import dataset_file, observation_directory

import importlib

import pickle

import numpy as np

import pandas as pd

import pytest

def module(name):
    modules = dict(learning='simulation.calibration', api='model.api', ocm='model.thermal', features='model.common.features', run='simulation.runner')
    return importlib.import_module(modules.get(name, 'research.iowa_beta_qc.' + name))

def source_fixture():
    n, horizon = 12, 180
    temperature = np.array([12., 16., 24., 14., 20., 28., 18., 22., 30., 13., 19., 27.])
    raw = np.full((n, horizon, 3), .2, np.float32)
    raw[:, :, :2] = temperature[:, None, None]
    lengths = np.full(n, horizon)
    context = np.column_stack([temperature, np.full(n, 8.), np.zeros((n, 3))]).astype(np.float32)
    units = pd.DataFrame(dict(u=range(n), block=[f'g{i}' for i in range(n)],
        random_group=[f'g{i}' for i in range(n)], site=[f's{i}' for i in range(n)],
        site_year=[f's{i}|2020' for i in range(n)]))
    rows = []
    for u, t in enumerate(temperature):
        rate = 22 * (((44 - t) / 14) * ((t - 8) / 22) ** (22 / 14)) ** .5
        for head in range(17):
            rows.append(dict(u=u, head=head, observed=(head + 1) * 30 / rate - 1,
                site=f's{u}', site_year=f's{u}|2020'))
    dates = pd.DataFrame(rows)
    visits = pd.DataFrame(dict(u=range(n), visit_das=np.full(n, 5.),
        category_lower=np.ones(n, int), category_upper=np.ones(n, int),
        site=units.site, site_year=units.site_year, statistic=['application'] * n))
    return raw, lengths, context, units, dates, visits

def test_beta_has_zero_cardinals_normalized_peak_and_distinct_branches():
    ocm = module('ocm')
    np.testing.assert_array_equal(ocm.beta_rate([-1, 8, 30, 44, 50], 1), [0, 0, 22, 0, 0])
    t = np.array([9., 16., 24., 29., 31., 36., 43.])
    # Yin Eq. 3 and Eq. 5: general beta exponents α,β, with α/β=(To−Tb)/(Tc−To).
    beta = 2.
    alpha = beta * 22 / 14
    coefficient = 22 / (22 ** alpha * 14 ** beta)
    independent = coefficient * (t - 8) ** alpha * (44 - t) ** beta
    np.testing.assert_allclose(ocm.beta_rate(t, beta), independent, rtol=2e-14)
    assert not np.allclose(ocm.beta_rate(t, 1), ocm.ocm_rate(t))
    np.testing.assert_allclose(ocm.ocm_rate(t), __import__('simulation.common.reference_validation', fromlist=['reference_rate']).reference_rate(t))
    assert np.isnan(ocm.beta_rate(np.nan, 1))

@pytest.mark.parametrize('curvature', [0, -1, np.nan, np.inf])
def test_beta_rejects_nonpositive_or_nonfinite_curvature(curvature):
    with pytest.raises(ValueError, match='curvature'):
        module('ocm').beta_rate([20.], curvature)

def test_progress_cache_separates_linear_and_beta_at_curvature_one():
    learning = module('learning')
    raw, lengths, context, units, dates, visits = source_fixture()
    cache = dict(raw=raw, lengths=lengths, context=context, units=units, progress={})
    d, v = learning._admit(dates, visits, np.arange(12), lengths, units)
    linear = learning._thermal_fit(cache, d, v, 'linear', 1., .25, 0, 17)[0]
    beta = learning._thermal_fit(cache, d, v, 'beta', 1., .25, 0, 17)[0]
    assert linear['response'] == 'linear' and beta['response'] == 'beta'
    assert ('linear', 1.) in cache['progress'] and ('beta', 1.) in cache['progress']
    assert not np.allclose(cache['progress'][('linear', 1.)], cache['progress'][('beta', 1.)])

def test_direct_beta_joint_loss_updates_all_threshold_gaps_from_initializer():
    learning = module('learning')
    raw, lengths, context, units, dates, visits = source_fixture()
    cache = dict(raw=raw, lengths=lengths, context=context, units=units, progress={})
    d, v = learning._admit(dates, visits, np.arange(12), lengths, units)
    initial = learning._thermal_fit(cache, d, v, 'beta', .5, .25, 0, 17)[0]
    fitted = learning._thermal_fit(cache, d, v, 'beta', .5, .25, 4, 17, fixed=True)[0]
    assert (np.diff(np.r_[0, fitted['thresholds']]) > 0).all()
    assert np.count_nonzero(abs(fitted['thresholds'] - initial['thresholds']) > 1e-5) == 17
    assert fitted['source_doi'] == '10.1016/0168-1923(95)02236-Q'

def test_five_families_keep_exact_beta_residual_baseline_and_monotone_predictions(tmp_path):
    learning, api = module('learning'), module('api')
    raw, lengths, context, units, dates, visits = source_fixture()
    bundle = learning.fit_bundle(raw, lengths, context, units, dates, visits.iloc[:0],
        np.arange(9), np.arange(9, 12), steps=0)
    assert len(bundle['models']) == 5
    assert bundle['models']['T']['response'] == 'linear'
    assert bundle['models']['nonlinear_T']['response'] == 'beta'
    assert bundle['models']['nonlinear_T']['curvature'] == .5
    predicted = learning.predict_bundle(bundle, raw, lengths, context, units, [11])
    for family in ['residual_RF', 'residual_MLP']:
        assert bundle['models'][family]['base'] is bundle['models']['nonlinear_T']
        np.testing.assert_allclose(predicted[family], predicted['nonlinear_T'], atol=1e-5)
    for values in predicted.values():
        assert (np.diff(values, axis=1) >= 0).all()
    assert bundle['models']['thermal_transformer']['response'] == 'linear'
    path = tmp_path / 'bundle.pkl'
    path.write_bytes(pickle.dumps(bundle))
    indexes = api.save_family_indexes(path)
    assert len(indexes) == 5
    for index in indexes:
        model = api.load(index)
        answer = api.predict(model, raw, lengths, context, units, [11])
        np.testing.assert_allclose(answer, predicted[model.family], atol=.02)
    path.write_bytes(path.read_bytes() + b'changed')
    with pytest.raises(ValueError, match='checksum'):
        api.load(indexes[0])

@pytest.mark.parametrize('steps', [0, 4])
def test_held_teacher_responses_never_select_their_own_beta_or_updates(steps):
    learning = module('learning')
    raw, lengths, context, units, dates, visits = source_fixture()
    cache = dict(raw=raw, lengths=lengths, context=context, units=units, progress={})
    d, v = learning._admit(dates, visits, np.arange(12), lengths, units)
    first, receipts = learning._teachers(cache, d, v, .25, steps, 117)
    held = receipts[0]['held_units']
    changed_d, changed_v = d.copy(), v.copy()
    changed_d.loc[changed_d.u.isin(held), 'observed'] += 60
    changed_v.loc[changed_v.u.isin(held), ['_lo', '_hi']] = 16
    second, changed_receipts = learning._teachers(cache, changed_d, changed_v, .25, steps, 117)
    np.testing.assert_array_equal(first[held], second[held])
    assert receipts[0]['curvature'] == changed_receipts[0]['curvature']
    for row in receipts:
        assert set(row['fit_units']).isdisjoint(row['held_units'])
        assert set(row['selection_fit_units']).isdisjoint(row['selection_tune_units'])
        assert set(row['selection_fit_units'] + row['selection_tune_units']).isdisjoint(row['held_units'])
        assert row['response'] == 'beta'
        if steps > 0:
            assert row['selected_steps'] > 0

def test_frozen_dataset_rejects_other_release_and_changed_arrays(tmp_path):
    data = module('data')
    ((observation_directory(tmp_path))).mkdir()
    ((dataset_file(tmp_path, 'manifest.json'))).write_text('{"version":"iowa_nonlinear_20261029"}')
    with pytest.raises(ValueError, match='version'):
        data.load(tmp_path)

def test_mixed_source_synthetic_fit_exercises_five_families_and_saved_links(tmp_path):
    learning, api = module('learning'), module('api')
    raw, lengths, context, units, dates, visits = source_fixture()
    bundle = learning.fit_bundle(raw, lengths, context, units, dates, visits,
        np.arange(9), np.arange(9, 12), steps=4)
    for family in ['T', 'nonlinear_T']:
        assert bundle['models'][family]['calibration_updates'] > 0
        assert bundle['receipts']['selected'][family]['selected_steps'] > 0
    for receipts in bundle['receipts']['teacher_memberships'].values():
        assert all(row['selected_steps'] > 0 for row in receipts)
    predicted = learning.predict_bundle(bundle, raw, lengths, context, units, [10, 11])
    for family, value in predicted.items():
        assert value.shape == (2, 17)
        assert np.isfinite(value).all()
        assert (np.diff(value, axis=1) >= 0).all()
        probabilities = learning.stage_probabilities(bundle, family, value, [5., 5.], ['application'] * 2)
        np.testing.assert_allclose(probabilities.sum(1), 1., atol=1e-6)
    path = tmp_path / 'bundle.pkl'
    path.write_bytes(pickle.dumps(bundle))
    assert len(api.save_family_indexes(path)) == 5
    bundle['models']['residual_MLP']['base'] = dict(bundle['models']['nonlinear_T'], curvature=4.)
    path.write_bytes(pickle.dumps(bundle))
    with pytest.raises(ValueError, match='baseline'):
        api.load(path, 'residual_MLP')

def test_event_thermal_feature_uses_each_teachers_beta_curvature():
    from types import SimpleNamespace
    features = module('features')
    raw = np.full((2, 40, 3), 20., np.float32)
    data = SimpleNamespace(raw=raw, lengths=np.array([40, 40]), context=np.zeros((2, 5)))
    base = np.full((2, 17), 5.)
    output = features.event_features(data, [0, 1], base, response='beta', curvature=[.5, 2.])
    normalized = (24 / 14) * (12 / 22) ** (22 / 14)
    np.testing.assert_allclose(output[:, 0, -1], [6 * 22 * normalized ** .5 / 1000,
        6 * 22 * normalized ** 2 / 1000], rtol=1e-6)

def test_portable_api_rejects_previous_release_and_foreign_response(tmp_path):
    api = module('api')
    path = tmp_path / 'bundle.pkl'
    path.write_bytes(pickle.dumps(dict(version='iowa_nonlinear_20261029', models={})))
    with pytest.raises(ValueError, match='version'):
        api.load(path, 'nonlinear_T')

def test_experiment_design_retains_eleven_current_cases_and_beta_signature(tmp_path):
    run = module('run')
    cases = run.design()
    assert len(cases) == 11
    assert all(case.joint_weight == .25 for case in cases)
    assert sum(case.protocol == 'random' for case in cases) == 5
    assert sum(case.protocol == 'spatial' for case in cases) == 5
    assert {case.cutoff for case in cases if case.protocol == 'temporal'} == {2011}
    ((observation_directory(tmp_path))).mkdir()
    ((dataset_file(tmp_path, 'manifest.json'))).write_text('{}')
    signature = run.fit_signature(tmp_path, cases[0], 0)
    assert signature['version'] == 'iowa_beta_qc_20261029'
    assert 'simulation/calibration.py' in signature['code_sha256']
    assert signature['thermal_response'] == 'beta'

def test_beta_response_remains_bounded_on_both_sides_for_all_declared_curvatures():
    ocm = module('ocm')
    temperatures = np.r_[-np.inf, np.linspace(-10, 60, 701), np.inf, np.nan]
    for curvature in [.25, .5, 1., 2., 4.]:
        with np.errstate(invalid='raise', over='raise'):
            response = ocm.beta_rate(temperatures, curvature)
        assert np.isnan(response[-1])
        assert ((response[:-1] >= 0) & (response[:-1] <= 22 + 1e-12)).all()
        lower = ocm.beta_rate(np.linspace(8, 30, 100), curvature)
        upper = ocm.beta_rate(np.linspace(30, 44, 100), curvature)
        assert (np.diff(lower) > 0).all()
        assert (np.diff(upper) < 0).all()

def test_case_runner_rejects_foreign_dataset_before_creating_fit_directory(tmp_path):
    from types import SimpleNamespace
    run = module('run')
    foreign = SimpleNamespace(base=tmp_path, metadata={'version': 'iowa_nonlinear_20261029'})
    with pytest.raises(ValueError, match='dataset version'):
        run.run_case(foreign, run.design()[0], steps=0)
    assert not (tmp_path / 'fits').exists()

def test_positive_thermal_budget_cannot_select_median_initialization_checkpoint():
    learning = module('learning')
    raw, lengths, context, units, dates, visits = source_fixture()
    cache = dict(raw=raw, lengths=lengths, context=context, units=units, progress={})
    fitting, fitting_visits = learning._admit(dates, visits.iloc[:0], np.arange(9), lengths, units)
    tuning, tuning_visits = learning._admit(dates, visits.iloc[:0], np.arange(9, 12), lengths, units)
    initial, _, _, _ = learning._thermal_fit(cache, fitting, fitting_visits,
        'beta', .5, .25, 0, 17)
    fitted, _, selected, history = learning._thermal_fit(cache, fitting, fitting_visits,
        'beta', .5, .25, 4, 17, (tuning, tuning_visits))
    assert selected > 0
    assert history[0]['step'] == 0
    assert history[0]['selection_eligible'] is False
    assert any(row['selection_eligible'] for row in history if row['step'] > 0)
    assert np.count_nonzero(abs(fitted['thresholds'] - initial['thresholds']) > 1e-5) == 17
    assert fitted['calibration_updates'] == selected
    selected_beta, _, beta_updates, trials = learning._select_beta(cache, fitting,
        fitting_visits, .25, 4, 17, (tuning, tuning_visits))
    assert beta_updates > 0
    assert all(trial['selected_steps'] > 0 for trial in trials)
    assert selected_beta['calibration_updates'] == beta_updates
