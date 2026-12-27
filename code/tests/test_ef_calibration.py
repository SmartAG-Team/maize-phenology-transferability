"""Numerical and separation invariants for the additional calibration evidence."""
import numpy as np
import pandas as pd
import pytest

from research.earths_future_revision import calibration


def test_warm_domain_excludes_all_linked_groups_from_source():
    units = pd.DataFrame({'u': np.arange(8), 'random_group': ['a', 'a', 'b', 'c', 'd', 'e', 'f', 'f'],
                          'block': ['a', 'a', 'b', 'c', 'd', 'e', 'f', 'f']})
    exposure = np.array([20., 16., 17., 18., 15., 16., 21., 17.])
    train, tune, target, direct = calibration.warm_domain_split(units, exposure, threshold=19., seed=7)
    assert set(target) == {0, 1, 6, 7}
    assert set(direct) == {0, 6}
    assert set(train) | set(tune) == {2, 3, 4, 5}
    assert not set(train) & set(tune)
    assert exposure[np.r_[train, tune]].max() < 19.
    for left, right in [(train, tune), (train, target), (tune, target)]:
        assert not set(units.loc[left, 'random_group']) & set(units.loc[right, 'random_group'])


def test_warm_domain_definition_does_not_use_response_values():
    units = pd.DataFrame({'u': np.arange(6), 'random_group': list('abcdef'), 'block': list('abcdef'),
                          'observed': [100., 101., 110., 200., 80., 90.]})
    first = calibration.warm_domain_split(units, np.array([16., 18., 20., 21., 15., 16.]), threshold=19.)
    units['observed'] = units.observed * 1000
    second = calibration.warm_domain_split(units, np.array([16., 18., 20., 21., 15., 16.]), threshold=19.)
    for a, b in zip(first, second):
        np.testing.assert_array_equal(a, b)


def test_calendar_schedule_is_weather_invariant_and_preserves_missing_crossings():
    thresholds = np.arange(1., 18.) * 8
    lengths = np.array([367, 80])
    raw = np.zeros((2, 367, 3))
    first = calibration.calendar_schedule(thresholds, lengths, ids=np.array([0, 1]), raw=raw)
    second = calibration.calendar_schedule(thresholds, lengths, ids=np.array([0, 1]), raw=raw + 35)
    np.testing.assert_array_equal(first, second)
    assert np.all(np.diff(first[0]) > 0)
    assert np.isfinite(first[1, 8]) and np.isnan(first[1, 9:]).all()


def test_candidate_selection_uses_tuning_availability_before_tuning_loss():
    trials = [dict(curvature=.25, selected_steps=320, invalid_fraction=.01, combined_selection_loss=.1,
                   test_mae=.01),
              dict(curvature=.125, selected_steps=80, invalid_fraction=0., combined_selection_loss=1.5,
                   test_mae=500.),
              dict(curvature=.0625, selected_steps=160, invalid_fraction=0., combined_selection_loss=1.6,
                   test_mae=.001)]
    assert calibration.choose_source_candidate(trials)['curvature'] == .125


def test_source_receipt_cannot_contain_a_target_normalization_unit():
    receipt = {'final_source_units': [0, 1], 'normalization_units': [0, 2]}
    with pytest.raises(ValueError, match='target'):
        calibration.assert_source_isolation(receipt, np.array([0, 1]), np.array([2, 3]))


def test_equal_missing_arrivals_do_not_become_zero_error():
    labels = pd.DataFrame({'u': [0, 1], 'stage_index': [16, 16], 'elapsed_days': [100., 100.],
                           'observation_role': ['onset', 'onset']})
    schedules = np.tile(np.arange(17.) * 10, (2, 1))
    schedules[1, 16] = np.nan
    errors = calibration.observation_errors(labels, schedules, np.array([0, 1]))
    assert errors[0] == 60.
    assert np.isnan(errors[1])


def test_native_dated_occurrence_scores_arrival_even_when_visit_is_compatible():
    labels = pd.DataFrame({'u': [0], 'stage_index': [0], 'elapsed_days': [15.],
                           'observation_role': ['stage_onset_date']})
    schedule = np.array([np.arange(10., 180., 10.)])
    assert calibration.observation_errors(labels, schedule, np.array([0]))[0] == -5.


def test_primary_comparison_matches_by_label_identity_not_file_order():
    new = pd.DataFrame({'label_id': ['b', 'a'], 'u': [1, 0], 'new_error_d': [20., 10.]})
    old = pd.DataFrame({'label_id': ['a', 'b'], 'u': [0, 1], 'protocol': ['spatial', 'spatial'],
                        'nonlinear_T_error_days': [1., 2.], 'residual_MLP_error_days': [3., 4.],
                        'T_error_days': [5., 6.]})
    result = calibration.match_primary_records(new, old)
    assert result.frozen_beta_error_d.tolist() == [2., 1.]
    assert result.new_error_d.tolist() == [20., 10.]
    with pytest.raises(ValueError, match='identit'):
        calibration.match_primary_records(new, pd.concat([old, old.iloc[:1]]))


def test_cached_calibration_rejects_incompatible_budget_without_changing_weights(tmp_path):
    weights=tmp_path/'models.pkl';weights.write_bytes(b'original fitted weights')
    signature={'max_steps':1280,'code':{'calibration.py':'abc'},'inputs':{'manifest':'data1'}}
    calibration.record_cache_contract(tmp_path,signature)
    calibration.validate_cache_contract(tmp_path,signature)
    with pytest.raises(ValueError,match='Incompatible calibration cache'):
        calibration.validate_cache_contract(tmp_path,{**signature,'max_steps':640})
    assert weights.read_bytes()==b'original fitted weights'


@pytest.mark.parametrize('changed',[
    {'max_steps':1280,'code':{'calibration.py':'changed'},'inputs':{'manifest':'data1'}},
    {'max_steps':1280,'code':{'calibration.py':'abc'},'inputs':{'manifest':'changed'}},
])
def test_cached_calibration_rejects_code_or_input_changes(tmp_path,changed):
    (tmp_path/'inner_k0.125.json').write_text('[{"step":1280}]')
    signature={'max_steps':1280,'code':{'calibration.py':'abc'},'inputs':{'manifest':'data1'}}
    calibration.record_cache_contract(tmp_path,signature)
    with pytest.raises(ValueError,match='Incompatible calibration cache'):
        calibration.validate_cache_contract(tmp_path,changed)


def test_cached_calibration_rejects_corrupted_artifact_and_unbound_cache(tmp_path):
    weights=tmp_path/'mlp_bundle.pkl';weights.write_bytes(b'original fitted weights')
    signature={'max_steps':320}
    with pytest.raises(ValueError,match='Unbound calibration cache'):
        calibration.validate_cache_contract(tmp_path,signature)
    calibration.record_cache_contract(tmp_path,signature)
    weights.write_bytes(b'changed fitted weights')
    with pytest.raises(ValueError,match='Changed calibration cache artifact'):
        calibration.validate_cache_contract(tmp_path,signature)


def test_cached_calibration_rejects_unrecorded_partial_history(tmp_path):
    calibration.record_cache_contract(tmp_path,{'max_steps':1280})
    (tmp_path/'inner_k0.125.json').write_text('[{"step":640}]')
    with pytest.raises(ValueError,match='Unbound calibration cache artifact'):
        calibration.validate_cache_contract(tmp_path,{'max_steps':1280})
