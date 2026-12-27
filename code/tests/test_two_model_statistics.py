"""Numerical contracts for the frozen linear-versus-MLP evidence replay."""
import numpy as np
import pandas as pd
import pytest


def _api(name):
    from research.earths_future_revision import two_model_statistics as stats
    return getattr(stats, name)


def test_two_model_paired_inference_uses_shared_cells_and_ratio_of_means():
    summary = _api('paired_summary')
    frame = pd.DataFrame({'weather_cell': ['a', 'a', 'b']})
    errors = np.array([[10., 6.], [8., 4.], [3., -1.]])
    scores, gains = summary(frame, errors, replicates=300, seed=2, family_size=2)
    assert scores.set_index(['metric', 'family']).loc[('mae_days', 'T'), 'value'] == 7.
    g = gains.set_index('metric')
    assert g.loc['gain_days', 'value'] == pytest.approx(10/3)
    assert g.loc['gain_percent', 'value'] == pytest.approx(1000/21)
    assert g.loc['gain_days', 'simultaneous_low'] <= g.loc['gain_days', 'low']
    assert g.loc['gain_days', 'simultaneous_high'] >= g.loc['gain_days', 'high']
    assert g.loc['gain_days', 'weather_cells'] == 2
    constant = summary(frame, [[10, 6], [8, 4], [5, 1]], replicates=300, seed=2)[1]
    assert constant.set_index('metric').loc['gain_days', ['low', 'high']].tolist() == [4., 4.]
    with pytest.raises(ValueError, match='finite'):
        summary(frame, [[10, 6], [8, np.nan], [3, 1]], replicates=30)


def test_native_scoring_preserves_onset_assessment_and_missing_predictions():
    score = _api('observation_scores')
    labels = pd.DataFrame(dict(u=[0, 0, 1], stage_index=[0, 0, 0], elapsed_days=[15., 15., 15.],
        observation_role=['stage_onset_date', 'growth_stage_assessment', 'stage_onset_date']))
    schedules = np.tile(np.arange(10., 180., 10.), (2, 1)); schedules[1, 0] = np.nan
    actual = score(labels, schedules, np.array([0, 1]))
    np.testing.assert_allclose(actual, [-5., 0., np.nan], equal_nan=True)
    with pytest.raises(ValueError, match='identity'):
        _api('align_schedules')([0, 1], schedules, [0, 2], schedules)


def test_heat_integral_respects_true_horizon_and_never_clips_or_imputes():
    integrate = _api('heat_exposure')
    weather = np.array([[10., 40., 40., 10., np.nan], [40., 40., 40., 40., 40.]])
    got = integrate(weather, [.5, 0.], [2.5, 5.], [4, 5], thresholds=[30.])
    np.testing.assert_allclose(got[:, 0], [1.5, 5.])
    got = integrate(weather, [0., -1.], [4.1, 3.], [4, 5], thresholds=[30.])
    assert np.isnan(got).all()
    weather[0, 1] = np.nan
    assert np.isnan(integrate(weather, [0., 0.], [3., 3.], [4, 5], thresholds=[30.])[0, 0])


def test_symmetric_error_gain_attribution_is_signed_additive_on_same_support():
    attribute = _api('error_gain_attribution')
    # Weather hot on days 2,3,4,6. Observed exposure=3, original [0,4)=2,
    # corrected [2,7)=4; hybrids [2,6)=3 and [0,5)=3. Both endpoint errors=1.
    weather = np.array([[10., 10., 40., 40., 40., 10., 40., 10.]])
    result = attribute(weather, [0.], [4.], [2.], [7.], [3.], [8], threshold=30.)
    assert result.loc[0, 'eligible']
    assert result.loc[0, 'timing'] == 0.
    assert result.loc[0, 'duration'] == 0.
    assert result.loc[0, 'total'] == 0.
    # A smaller horizon excludes the corrected hybrid rather than clipping it.
    bad = attribute(weather, [0.], [4.], [5.], [7.], [3.], [8], threshold=30.)
    assert not bad.loc[0, 'eligible']  # s1+d0=9 exceeds horizon.
    assert np.isnan(bad.loc[0, 'total'])
    weather2 = np.array([[10., 10., 40., 40., 40., 40., 10., 10.]])
    good = attribute(weather2, [0.], [4.], [2.], [6.], [4.], [8], threshold=30.)
    assert good.loc[0, 'timing'] == 2.
    assert good.loc[0, 'duration'] == 0.
    assert good.loc[0, 'total'] == 2.
    assert good.loc[0, 'duration_minus_timing'] == -2.


def test_location_aggregation_keeps_sources_distinct_and_weights_locations_equally():
    aggregate = _api('location_means')
    records = pd.DataFrame(dict(source=['A','A','A','B'], latitude=[1.,1.,2.,1.], longitude=[1.,1.,2.,1.],
        weather_cell=['a','a','b','a'],en_zone=['Z']*4, linear_mae=[1.,9.,20.,30.],mlp_mae=[0.,4.,10.,20.]))
    local = aggregate(records, ['linear_mae','mlp_mae'])
    assert len(local) == 3
    assert local.linear_mae.mean() == pytest.approx(55/3)
    assert local.nseq.sum() == 4
    assert local.set_index('source').loc['B','linear_mae'] == 30.


def test_provider_balancing_is_not_a_publication_evaluation_policy():
    weights = _api('evaluation_weights')
    frame = pd.DataFrame(dict(source=['A','A','B'],en_zone=['Z1','Z1','Z2']))
    with pytest.raises(ValueError,match='Unknown evaluation policy'):
        weights(frame, 'equal_source')


def test_cache_checks_source_output_hashes_and_selected_model_identity(tmp_path, monkeypatch):
    import json
    from research.earths_future_revision import two_model_statistics as stats
    monkeypatch.setattr(stats, 'HIST', tmp_path)
    source = tmp_path/'input.txt';source.write_text('frozen')
    table = tmp_path/'scores.csv';table.write_text('family,value\nT,2\nlinear_MLP,1\n')
    proof = dict(complete=True,families=['T','linear_MLP'],bootstrap_draws=30,seed=2,
        source_sha256={str(source):stats.sha(source)},output_sha256={table.name:stats.sha(table)},
        tables={'scores':table.name})
    def save(): (tmp_path/'verification.json').write_text(json.dumps(proof))
    save();assert stats._cached(30,2)['scores'].value.tolist() == [2,1]
    table.write_text('family,value\nT,200\nlinear_MLP,1\n')
    assert stats._cached(30,2) is None
    proof['output_sha256'][table.name]=stats.sha(table);save()
    source.write_text('changed')
    assert stats._cached(30,2) is None
    proof['source_sha256'][str(source)]=stats.sha(source)
    proof['families']=['T','other_model'];save()
    assert stats._cached(30,2) is None


def test_record_level_bootstrap_reports_observations_and_unique_sequences_separately():
    frame=pd.DataFrame(dict(weather_cell=['a','a','b'],u=[0,0,1],location_id=['A','A','B']))
    scores,_=_api('paired_summary')(frame,[[10.,6.],[8.,4.],[3.,1.]],replicates=30)
    assert scores.sequences.eq(2).all()
    assert scores.observations.eq(3).all()


def test_attribution_preserves_cancellation_between_signed_components():
    weather=np.array([[10.,10.,40.,40.,40.,40.,10.,10.]])
    a=_api('error_gain_attribution')(weather,[0.],[4.],[2.],[4.],[4.],[8],threshold=30.)
    assert a.loc[0,'timing']==2.
    assert a.loc[0,'duration']==-2.
    assert a.loc[0,'total']==0.
    assert a.loc[0,'duration_minus_timing']==-4.


def test_block_resampling_preserves_weather_support_and_reports_actual_draw_clusters():
    frame=pd.DataFrame(dict(weather_cell=['a','b','c'],block=['west','west','east']))
    scores,_=_api('paired_summary')(frame,[[10.,6.],[8.,4.],[3.,1.]],replicates=30,cluster='block')
    assert scores.weather_cells.eq(3).all()
    assert scores.resampling_clusters.eq(2).all()


def test_frozen_schedule_receipt_rejects_tampered_array_before_replay(tmp_path):
    import json
    from research.earths_future_revision import two_model_statistics as stats
    path=tmp_path/'stage_schedules.npz';np.savez(path,u=np.array([0]),T=np.array([[1.]]))
    (tmp_path/'complete.json').write_text(json.dumps(dict(complete=True,files={path.name:stats.sha(path)})))
    verify=_api('verify_schedule_receipt')
    verify(tmp_path)
    np.savez(path,u=np.array([0]),T=np.array([[100.]]))
    with pytest.raises(ValueError,match='schedule'):
        verify(tmp_path)
