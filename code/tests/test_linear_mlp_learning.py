"""Catch beta-feature leakage, held-group teacher leakage and target normalization."""
import copy
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from model.prediction import _predict_artifact


def sample():
    n,h=8,80
    raw=np.full((n,h,3),15.,np.float32);raw[:,:,1]=25.
    units=pd.DataFrame(dict(u=np.arange(n),site=[f's{i}' for i in range(n)],
        site_year=[f's{i}:2000' for i in range(n)],block=[f'b{i}' for i in range(n)]))
    dates=pd.DataFrame([dict(u=u,head=j,observed=3*(j+1)+2.,source='DWD',
        site=f's{u}',site_year=f's{u}:2000') for u in range(n) for j in range(17)])
    visits=pd.DataFrame(columns=['u','visit_das','category_lower','category_upper'])
    base=dict(kind='thermal',response='linear',curvature=1.,thresholds=36.*np.arange(1,18))
    return SimpleNamespace(raw=raw,lengths=np.full(n,h),context=np.zeros((n,5),np.float32),
        units=units,dates=dates,visits=visits),base


def test_linear_features_use_linear_rate_and_exclude_target_from_normalization():
    from research.earths_future_revision.linear_mlp_learning import residual_data
    data,base=sample();ids=np.arange(8)
    teacher=np.tile(3.*np.arange(1,18),(8,1))
    cache=dict(raw=data.raw,lengths=data.lengths,context=data.context,units=data.units,progress={})
    dates=data.dates[data.dates.u.lt(4)]
    _,x,valid,mean,scale=residual_data(cache,dates,data.visits,.25,teacher,'linear',np.ones(8))
    # First predicted arrival=3d; four mean-temperature20C days × linear rate12.
    assert x[0,0,-1]==pytest.approx(.048)
    assert not valid[4:].any()
    data.context[4:]=10000.
    _,_,_,mean2,scale2=residual_data(cache,dates,data.visits,.25,teacher,'linear',np.ones(8))
    np.testing.assert_array_equal(mean,mean2);np.testing.assert_array_equal(scale,scale2)


def test_teachers_never_use_their_held_response_or_group():
    from research.earths_future_revision.linear_mlp_learning import linear_teachers
    data,base=sample()
    cache=dict(raw=data.raw,lengths=data.lengths,context=data.context,units=data.units,progress={})
    first,receipts=linear_teachers(cache,data.dates,data.visits,.25,0,17)
    changed=data.dates.copy();changed.loc[changed.u.eq(0),'observed']+=12.
    second,_=linear_teachers(cache,changed,data.visits,.25,0,17)
    np.testing.assert_array_equal(first[0],second[0])
    for r in receipts:
        assert not set(r['fit_blocks'])&set(r['held_blocks'])
        assert not set(r['selection_fit_blocks'])&set(r['selection_tune_blocks'])
        assert not set(r['fit_units'])&set(r['held_units'])
        assert r['response']=='linear'


def test_zero_correction_preserves_base_missingness_and_serialization():
    from research.earths_future_revision.linear_mlp_learning import fit_bundle
    import pickle
    data,base=sample();before=copy.deepcopy(base)
    bundle=fit_bundle(data,np.arange(4),np.array([4,5]),base,selected_steps=0,steps=0,seed=17)
    artifact=bundle['model'];ids=np.array([6,7])
    actual=_predict_artifact(artifact,data.raw,data.lengths,data.context,data.units,ids)
    expected=_predict_artifact(base,data.raw,data.lengths,data.context,data.units,ids)
    np.testing.assert_array_equal(actual,expected)
    restored=pickle.loads(pickle.dumps(artifact))
    np.testing.assert_array_equal(actual,_predict_artifact(restored,data.raw,data.lengths,data.context,data.units,ids))
    assert np.all(np.diff(actual,axis=1)>=0)
    np.testing.assert_array_equal(base['thresholds'],before['thresholds'])
    assert set(bundle['receipts']['normalization_units'])<=set(range(6))
    assert not set(bundle['receipts']['normalization_units'])&{6,7}
    short=data.lengths.copy();short[6]=20
    limited=_predict_artifact(artifact,data.raw,short,data.context,data.units,ids)
    assert np.isnan(limited[0,6:]).all()


def test_outer_target_changes_do_not_change_fit():
    from research.earths_future_revision.linear_mlp_learning import fit_bundle
    data,base=sample()
    a=fit_bundle(data,np.arange(4),np.array([4,5]),base,selected_steps=0,steps=4,seed=17)
    data.dates.loc[data.dates.u.ge(6),'observed']=70.
    data.context[6:]=500.
    b=fit_bundle(data,np.arange(4),np.array([4,5]),base,selected_steps=0,steps=4,seed=17)
    for key in a['model']['state']:
        np.testing.assert_array_equal(a['model']['state'][key],b['model']['state'][key])
    np.testing.assert_array_equal(a['model']['mean'],b['model']['mean'])
    np.testing.assert_array_equal(a['model']['scale'],b['model']['scale'])


def test_fit_rejects_overlapping_source_selection_groups():
    from research.earths_future_revision.linear_mlp_learning import fit_bundle
    data,base=sample();data.units.loc[4,'block']='b0'
    with pytest.raises(ValueError,match='overlap'):
        fit_bundle(data,np.arange(4),np.array([4,5]),base,selected_steps=0,steps=0)
