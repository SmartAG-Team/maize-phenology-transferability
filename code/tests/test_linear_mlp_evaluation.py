"""Paired interaction and identity/missingness checks for the four-model trial."""
import numpy as np
import pandas as pd
import pytest


def test_gain_interaction_is_paired_difference_and_relative_gains_use_mean_error():
    from research.earths_future_revision.linear_mlp_evaluation import paired_summary
    frame=pd.DataFrame(dict(weather_cell=['a','b']))
    errors=np.array([[10.,6.,6.,5.],[8.,4.,4.,3.]])
    result=paired_summary(frame,errors,replicates=100).set_index(['metric','family'])
    assert result.loc[('mae_days','T'),'value']==9.
    assert result.loc[('mae_days','linear_MLP'),'value']==5.
    assert result.loc[('gain_days','linear'),'value']==4.
    assert result.loc[('gain_days','beta'),'value']==1.
    assert result.loc[('gain_interaction_days','linear_minus_beta'),'value']==3.
    assert result.loc[('gain_interaction_days','linear_minus_beta'),'low']==3.
    assert result.loc[('gain_percent','linear'),'value']==pytest.approx(400/9)
    assert result.loc[('gain_percent','beta'),'value']==20.


def test_matching_uses_protocol_label_and_unit_and_rejects_duplicate_or_missing_identity():
    from research.earths_future_revision.linear_mlp_evaluation import align_predictions
    old=pd.DataFrame(dict(protocol=['spatial','spatial'],label_id=['a','b'],u=[0,1]))
    new=pd.DataFrame(dict(protocol=['spatial','spatial'],label_id=['b','a'],u=[1,0],linear_MLP_error_days=[4.,2.]))
    assert align_predictions(old,new).linear_MLP_error_days.tolist()==[2.,4.]
    with pytest.raises(ValueError,match='duplicate'):
        align_predictions(old,pd.concat([new,new.iloc[:1]]))
    with pytest.raises(ValueError,match='identity'):
        align_predictions(old,new.iloc[:1])
    bad=new.copy();bad.loc[0,'u']=4
    with pytest.raises(ValueError,match='identity'):
        align_predictions(old,bad)


def test_observation_scores_keep_native_operator_and_never_impute_missing():
    from research.earths_future_revision.linear_mlp_evaluation import observation_scores
    labels=pd.DataFrame(dict(u=[0,0,1],stage_index=[0,0,0],elapsed_days=[15.,15.,15.],
        observation_role=['stage_onset_date','growth_stage_assessment','stage_onset_date']))
    dates=np.tile(np.arange(10.,180.,10.),(2,1));dates[1,0]=np.nan
    errors=observation_scores(labels,dates,np.array([0,1]))
    assert errors[0]==-5.
    assert errors[1]==0.
    assert np.isnan(errors[2])


def test_simultaneous_intervals_are_only_emitted_for_declared_primary_family():
    from research.earths_future_revision.linear_mlp_evaluation import paired_summary
    frame=pd.DataFrame(dict(weather_cell=['a','b']))
    errors=np.array([[10.,6.,6.,5.],[8.,4.,4.,3.]])
    secondary=paired_summary(frame,errors,replicates=100,primary_family_size=None)
    assert secondary.simultaneous_low.isna().all()
    primary=paired_summary(frame,errors,replicates=100,primary_family_size=3)
    row=primary[primary.metric.eq('gain_interaction_days')].iloc[0]
    assert row.simultaneous_low==3. and row.simultaneous_high==3.
    assert row.simultaneous_family_size==3
