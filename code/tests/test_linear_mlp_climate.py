"""Climate application uses each site's saved spatial model and matched finite support."""
import numpy as np
import pandas as pd


def test_apply_models_preserves_site_case_assignment_with_zero_corrections():
    from research.earths_future_revision.linear_mlp_climate import apply_models
    from model.common.features import _event
    from model.common.state import _state
    from model.mlp.model import _mlp
    raw=np.full((2,367,3),15.,np.float32);raw[:,:,1]=25.
    context=np.zeros((2,5),np.float32);sites=pd.DataFrame(dict(case=['one','two']))
    base=dict(kind='thermal',response='linear',curvature=1.,thresholds=36.*np.arange(1,18))
    features=_event(raw,np.array([367,367]),context,np.array([0]),np.array([3.*np.arange(1,18)]),'linear',1.)
    net=_mlp(features.shape[-1]);state=_state(net)
    a=dict(kind='MLP',base=base,state=state,mean=np.zeros(features.shape[-1]),scale=np.ones(features.shape[-1]))
    b={**a,'base':{**base,'thresholds':72.*np.arange(1,18)}}
    result=apply_models(sites,raw,context,{'one':a,'two':b})
    # The original thermal convention counts the first weather day at DAS0.
    np.testing.assert_allclose(result[:,0],[2.,5.],atol=1e-5)


def test_climate_summary_retains_one_identical_finite_cohort_for_all_four():
    from research.earths_future_revision.linear_mlp_climate import summarize_climate
    x=np.zeros((2,3,2,3,4,3),float)
    x[:,0]=1.
    x[:,1]=3.;x[:,2]=5.
    x[0,2,0,1,1,0]=np.nan
    sites=pd.DataFrame(dict(weather_cell=['a','b','c'],en_zone=['ATC','MDS','MDS']))
    tables=summarize_climate(x,sites,gcms=['g1','g2'])
    assert tables['site_support'].used_all_four.tolist()==[True,False,True]
    q=tables['regional_ensemble_responses'].query("en_zone=='all' and scenario=='ssp585'")
    assert q.sites.eq(2).all()
    assert q.change_d.eq(4.).all()
    assert q.baseline_exposure_d.eq(1.).all()
    assert q.family.nunique()==4


def test_changed_forcing_cannot_reuse_cached_climate_season(tmp_path):
    from research.earths_future_revision.linear_mlp_climate import climate_signature,verify_cached_season
    from research.earths_future_revision.verification import sha
    import json,pytest
    sites=tmp_path/'sites.csv';sites.write_text('site\na\n')
    original=tmp_path/'original.npz';original.write_bytes(b'original selected heat')
    forcing=tmp_path/'climate.h5';forcing.write_bytes(b'weather version one')
    signature=climate_signature({},sites,original,[forcing])
    cached=tmp_path/'season.npz';cached.write_bytes(b'predictions')
    cached.with_suffix('.json').write_text(json.dumps(dict(signature=signature,sha256=sha(cached))))
    assert verify_cached_season(cached,signature)
    forcing.write_bytes(b'weather version two')
    changed=climate_signature({},sites,original,[forcing])
    assert changed!=signature
    with pytest.raises(ValueError,match='signature'):
        verify_cached_season(cached,changed)
