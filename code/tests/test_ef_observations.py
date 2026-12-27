"""Numerical and provenance checks for native-event sensitivity analyses."""

import numpy as np
import pandas as pd
import pytest

from research.earths_future_revision import observations as obs


def crosswalk():
    return pd.DataFrame({
        'BBCH': [9, 31, 61, 75, 85, 87, 88],
        'label': ['VE', 'V6', 'R1', 'R3', 'R5', 'R6', 'R6'],
        'maize_standard_code': [True, True, True, True, True, True, False],
        'conversion_basis': ['emergence_anchor', 'node_proxy', 'sex_ambiguous_flowering_approximation',
                             'milk_morphology_anchor', 'late_dough_dent_approximation',
                             'physiological_maturity_anchor', 'provider_nonstandard_point_imputation'],
        'conversion_confidence': ['high', 'low', 'low', 'high', 'moderate', 'high', 'low'],
        'source_criterion': ['emergence', 'node', 'flowering', 'milk', 'dough', 'black layer', 'unspecified'],
    })


def labels():
    return pd.DataFrame({
        'label_id': ['a', 'b', 'c', 'd', 'e', 'f', 'g'],
        'source': ['C2D2', 'DWD', 'DWD', 'DWD', 'C2D2', 'DWD', 'C2D2'],
        'BBCH_selected': [9., 31., 61., 75., 85., 87., 88.],
        'stage': ['VE', 'V6', 'R1', 'R3', 'R5', 'R6', 'R6'],
        'Iowa_raw': ['VE', 'V6', 'R1', 'R3', 'R5', 'R6', 'R6'],
        'monotonic_adjusted': [False] * 7,
        'observation_role': ['stage_at_visit', 'stage_onset_date', 'stage_onset_date',
                             'stage_onset_date', 'stage_at_visit', 'stage_onset_date', 'stage_at_visit'],
        'u': [0, 1, 1, 1, 2, 1, 3],
        'unit': ['u0', 'u1', 'u1', 'u1', 'u2', 'u1', 'u3'],
        'weather_cell': ['x', 'y', 'y', 'y', 'z', 'y', 'w'],
        'stage_index': [0, 6, 11, 13, 15, 16, 16],
        'elapsed_days': [10., 40., 70., 90., 100., 120., 130.],
    })


def test_anchor_sensitivity_excludes_nonstandard_and_biologically_ambiguous_proxies():
    # A node, sex-ambiguous flowering, or dough record must not become a morphology anchor.
    out = obs.annotate_targets(labels(), crosswalk())
    assert out.loc[out.morphology_anchor, 'label_id'].tolist() == ['a', 'd', 'f']
    assert out.loc[~out.standard_native_code, 'label_id'].tolist() == ['g']
    assert out.loc[out.label_id.eq('c'), 'native_target'].item() == 'DWD male-flowering onset'
    assert not out.exact_iowa_equivalence.any()


def test_promoted_records_cannot_enter_conservative_target_subset():
    x = labels()
    x.loc[0, ['stage', 'stage_index', 'monotonic_adjusted']] = ['R6', 16, True]
    out = obs.annotate_targets(x, crosswalk())
    assert not out.loc[out.label_id.eq('a'), 'chronology_unchanged'].item()
    masks = obs.cohort_masks(out)
    assert not masks['morphology_anchors'][0]
    assert not masks['standard_codes_no_promotion'][0]


def test_join_rejects_identity_mismatch_and_duplicate_protocol_labels():
    target = obs.annotate_targets(labels(), crosswalk())
    prediction = labels()[['label_id', 'source', 'u', 'unit', 'weather_cell', 'stage_index', 'stage', 'elapsed_days']].copy()
    prediction['protocol'] = 'spatial'
    for family in obs.FAMILIES:
        prediction[family + '_error_days'] = 0.
    assert len(obs.join_predictions(prediction, target)) == 7
    bad = prediction.copy()
    bad.loc[0, 'u'] = 99
    with pytest.raises(ValueError, match='u'):
        obs.join_predictions(bad, target)
    with pytest.raises(ValueError, match='Repeated'):
        obs.join_predictions(pd.concat([prediction, prediction.iloc[:1]]), target)


def test_exposure_windows_pool_recorded_stage_dates_from_both_sources():
    x = labels().loc[lambda q: q.label_id.isin(['c', 'd'])].copy()
    visits = x.assign(source='C2D2', observation_role='stage_at_visit', u=2, unit='u2')
    visits['label_id'] = ['visit_flowering', 'visit_milk']
    visits['BBCH_selected'] = [65., 75.]
    visits['elapsed_days'] = [80., 100.]
    x = pd.concat([x, visits], ignore_index=True)
    result = obs.native_windows(x)
    assert result.index.tolist() == [1, 2]
    assert result.observed_start.tolist() == [70., 80.]
    assert result.observed_end.tolist() == [90., 100.]
    # An incomplete sequence has no observed exposure window, regardless of source.
    assert obs.native_windows(x[x.label_id.ne('visit_milk')]).index.tolist() == [1]


def test_exposure_window_eligibility_does_not_depend_on_observation_role():
    x = labels().loc[lambda q: q.label_id.isin(['c', 'd'])].copy()
    x['source'] = 'C2D2'
    x['observation_role'] = 'stage_at_visit'
    result = obs.native_windows(x)
    assert result.index.tolist() == [1]
    assert result.observed_start.tolist() == [70.]
    assert result.observed_end.tolist() == [90.]


def test_native_window_rejects_multiple_native_dates_and_reversed_intervals():
    x = labels()
    with pytest.raises(ValueError, match='Duplicate'):
        obs.native_windows(pd.concat([x, x[x.label_id.eq('c')]]))
    x.loc[x.label_id.eq('d'), 'elapsed_days'] = 50
    with pytest.raises(ValueError, match='Reversed'):
        obs.native_windows(x)


def test_interval_decomposition_and_distinct_observation_operators():
    schedule = np.c_[np.array([[0., 10., 20.], [0., 10., 20.]]), np.full((2, 14), 30.)]
    # A stage assessment inside [10,20] is compatible; an arrival dated15 has error -5.
    assert obs.temporal_errors(schedule, np.array([1, 1]), np.array([15., 15.]),
                               np.array([False, True])).tolist() == [-5., 0.]
    effects = obs.interval_decomposition(np.array([14.]), np.array([0.]), np.array([10.]),
                                         np.array([-5.]), np.array([15.]))
    assert effects['mae_change'].tolist() == [-4.]
    assert effects['centre_contribution'].tolist() == [0.]
    assert effects['width_contribution'].tolist() == [-4.]


def test_fractional_exposure_uses_recorded_window_without_clipping():
    exposure = obs.integrate_native_exposure(np.array([[20., 31., 35., 20.]]),
                                             np.array([.5]), np.array([2.25]), 30.)
    assert exposure.tolist() == [1.25]
    with pytest.raises(ValueError, match='window'):
        obs.integrate_native_exposure(np.array([[31., 35.]]), np.array([0.]), np.array([3.]), 30.)


def test_paired_scores_use_same_finite_observations_for_every_model():
    frame = pd.DataFrame({'weather_cell': ['x', 'x', 'y']})
    errors = np.tile(np.array([1., 3., 2.])[:, None], (1, 5))
    errors[:, 3] = [0., 2., 1.]
    scores, contrasts = obs.summarize_errors(frame, errors, replicates=0)
    beta = scores[(scores.family == 'nonlinear_T') & (scores.metric == 'mae_days')]
    assert beta.value.item() == 2.
    contrast = contrasts[(contrasts.family == 'residual_MLP') & (contrasts.metric == 'mae_days')]
    assert contrast.value.item() == -1.
    assert contrast.observations.item() == 3
    errors[0, 0] = np.nan
    with pytest.raises(ValueError, match='finite'):
        obs.summarize_errors(frame, errors, replicates=0)
