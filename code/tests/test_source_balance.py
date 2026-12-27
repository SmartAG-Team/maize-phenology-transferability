"""Protect estimands, source masses and shared-support handling."""
import numpy as np
import pandas as pd
import pytest
from simulation.common.observations import _weights


def test_source_mass_survives_unequal_record_numbers_and_subsetting():
    # A regression to record weighting would give DWD 90%, rather than 25%.
    d = pd.DataFrame(dict(source=['DWD']*9+['C2D2'], head=[0]*10,
        site=['g']*9+['e'], site_year=['g:1']*9+['e:1'],u=range(10),
        _source_mass=[.25]*9+[.75]))
    w = _weights(d)
    assert w[:9].sum() == pytest.approx(.25)
    assert w[9] == pytest.approx(.75)
    s = d.iloc[[0,1,9]]
    assert _weights(s)[:2].sum() == pytest.approx(.25)


def test_source_mass_rejects_inconsistent_source_values():
    d = pd.DataFrame(dict(source=['DWD','DWD','C2D2'],head=[0]*3,
        site=['a','a','b'],site_year=['a1','a1','b1'],u=[0,1,2],
        _source_mass=[.25,.5,.75]))
    with pytest.raises(ValueError,match='source'):
        _weights(d)


def test_equal_source_evaluation_is_invariant_to_record_replication():
    from research.earths_future_revision.source_balance import evaluation_design
    d = pd.DataFrame(dict(source=['DWD','DWD','C2D2'],weather_cell=['a','a','b'],
        en_zone=['X']*3,stage=['R1']*3,year=[2010]*3))
    h,w,m = evaluation_design(d,'source')
    assert np.dot(w, np.array([1.,1.,9.])) == pytest.approx(5.)
    assert m.sum()==3


def test_shared_support_excludes_unrepresented_stage_zone_combinations():
    from research.earths_future_revision.source_balance import evaluation_design
    d=pd.DataFrame(dict(source=['DWD','C2D2','DWD','C2D2'],
        weather_cell=['a','b','c','d'],en_zone=['X','X','Y','Y'],
        stage=['R1','R1','R3','R6'],year=[2010]*4))
    h,w,m=evaluation_design(d,'shared')
    assert m.tolist()==[True,True,False,False]
    assert w.tolist()==pytest.approx([.5,.5])


def test_common_date_targets_preserve_both_sources_and_date_values():
    from research.earths_future_revision.source_balance import date_targets
    labels=pd.DataFrame(dict(u=[0,1],source=['DWD','C2D2'],stage_index=[10,10],
        elapsed_days=[70.,80.],label_id=['x','y']))
    units=pd.DataFrame(dict(u=[0,1],site=['s0','s1'],site_year=['s0:1','s1:1']))
    d=date_targets(labels,units,.25)
    assert d.observed.tolist()==[70.,80.]
    assert d._source_mass.tolist()==[.25,.75]


def test_shared_record_comparison_uses_exactly_the_same_support():
    from research.earths_future_revision.source_balance import evaluation_design
    d=pd.DataFrame(dict(source=['DWD','DWD','C2D2','DWD'],
        weather_cell=['a','a','b','c'],en_zone=['X','X','X','Y'],
        stage=['R1','R1','R1','R3'],year=[2010]*4))
    _,w,m=evaluation_design(d,'shared_record')
    assert m.tolist()==[True,True,True,False]
    assert w.tolist()==pytest.approx([1/3]*3)


def test_shared_cell_bootstrap_keeps_constant_paired_contrast_exact():
    from research.earths_future_revision.source_balance import evaluation_design,cluster_estimates
    d=pd.DataFrame(dict(source=['DWD','DWD','C2D2'],
        weather_cell=['a','b','a'],en_zone=['X']*3,stage=['R1']*3,year=[2010]*3))
    h,w,m=evaluation_design(d,'source')
    point,low,high=cluster_estimates(d,np.array([[1.,-2.],[3.,-2.],[9.,-2.]]),h,w,100)
    assert point.tolist()==pytest.approx([5.5,-2.])
    assert low[1]==pytest.approx(-2.)
    assert high[1]==pytest.approx(-2.)


def test_finite_tuning_errors_retain_the_declared_source_masses():
    from simulation.common.selection import _finite_date_mae
    d=pd.DataFrame(dict(source=['DWD','DWD','C2D2','C2D2'],observed=[0.]*4,
        _source_mass=[.5]*4))
    # Dropping one C2D2 prediction must not lower its declared 50% mass.
    assert _finite_date_mae(d,np.array([1.,1.,9.,np.nan]),np.array([.25]*4))==pytest.approx(5.)
    assert _finite_date_mae(d,np.array([1.,1.,np.nan,np.nan]),np.array([.25]*4)) is None


def test_explicit_two_source_weights_reject_a_missing_source():
    d=pd.DataFrame(dict(source=['DWD'],head=[0],site=['a'],site_year=['a:1'],u=[0],_source_mass=[.25]))
    with pytest.raises(ValueError,match='source'):_weights(d)


def test_preserved_calibration_scores_are_recomputed_and_tampering_rejected():
    from research.earths_future_revision.source_balance_verify import verify_preserved_scores
    records=pd.DataFrame(dict(source=['DWD','C2D2'],common_finite=[True,True],
        nonlinear_T_error_d=[1.,-3.]))
    scores=pd.DataFrame(dict(source=['all','all'],model=['nonlinear_T']*2,
        metric=['mae_d','bias_d'],value=[2.,-1.]))
    assert verify_preserved_scores(records,scores)==2
    scores.loc[0,'value']=3.
    with pytest.raises(ValueError,match='preserved'):
        verify_preserved_scores(records,scores)


def test_finalize_binds_the_written_readme_not_its_previous_version(tmp_path,monkeypatch):
    import json,hashlib
    from research.earths_future_revision import source_balance_publication as publication
    for n in ['evaluation_complete.json','evaluation_independent_verification.json',
            'refit_complete.json','refit_independent_verification.json','preserved_calibration_verification.json']:
        (tmp_path/n).write_text(json.dumps({'complete':True}))
    (tmp_path/'README.md').write_text('Previous documentation')
    monkeypatch.setattr(publication,'DEST',tmp_path)
    publication.finalize()
    proof=json.loads((tmp_path/'summary.json').read_text())
    assert proof['output_sha256']['README.md']==hashlib.sha256((tmp_path/'README.md').read_bytes()).hexdigest()
