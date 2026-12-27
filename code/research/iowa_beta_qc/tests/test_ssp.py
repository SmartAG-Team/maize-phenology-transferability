import numpy as np

import pytest

from research.iowa_beta_qc.ssp_climate import decode_features

from research.iowa_beta_qc.ssp_analysis import build_inputs, period_responses

from research.iowa_beta_qc.ssp_results import same_year_mask

import pandas as pd

def test_climate_cells_reorder_without_imputing_missing_temperatures():
    features=[{'properties':{'cell':'b','array':[[273.15,283.15],[274.15,284.15]]}}]
    actual=decode_features(features,['a','b'],2)
    assert np.isnan(actual[0]).all()
    np.testing.assert_allclose(actual[1],[[0,10],[1,11]],atol=1e-4)

def test_climate_rejects_lost_days_and_wrong_units():
    with pytest.raises(ValueError,match='calendar'):
        decode_features([{'properties':{'cell':'a','array':[[273,280]]}}],['a'],2)
    with pytest.raises(ValueError,match='unit'):
        decode_features([{'properties':{'cell':'a','array':[[7,13]]}}],['a'],1)

def test_archive_preserves_reversed_extrema_for_explicit_preprocessing_audit():
    actual=decode_features([{'properties':{'cell':'a','array':[[273.20,273.15]]}}],['a'],1)
    np.testing.assert_allclose(actual[0,0],[.05,0],atol=1e-4)

def test_climate_rejects_duplicate_cells():
    f={'properties':{'cell':'a','array':[[273,280]]}}
    with pytest.raises(ValueError,match='Duplicate'):
        decode_features([f,f],['a'],1)

def test_windows_follow_leap_calendar_and_keep_historical_climate_context():
    dates=pd.date_range('2020-01-01','2021-12-31').values.astype('datetime64[D]')
    temperature=np.zeros((2,len(dates),2));temperature[0,:,0]=np.arange(len(dates));temperature[:,:,1]=temperature[:,:,0]+10
    sites=pd.DataFrame({'gddp_cell':['b','a'],'latitude':[50.,40.],'sowing_doy':[60,61],
                        'mat_c':[11.,12.],'dtr_c':[7.,8.]})
    raw,context,valid=build_inputs(sites,dates,temperature,['a','b'],2020)
    assert raw.shape==(2,367,3) and valid.all()
    assert raw[1,0,0]==60 and raw[1,-1,0]==426
    np.testing.assert_array_equal(context[:,:2],[[11.,7.],[12.,8.]])
    temperature[0,60]=[15.,14.]
    corrected,_,_=build_inputs(sites,dates,temperature,['a','b'],2020)
    np.testing.assert_array_equal(corrected[1,0,:2],[14.,15.])
    dates=dates[dates!=np.datetime64('2020-03-01')]
    with pytest.raises(ValueError,match='calendar'):
        build_inputs(sites,dates,temperature[:,:len(dates)],['a','b'],2020)

def test_period_comparison_keeps_same_complete_sites_and_no_year_pairing():
    # axes: GCM, historical/SSP245/SSP585, year, site, family, VT/R6
    a=np.zeros((2,3,2,3,2,2))
    a[:,0]=[100.,200.];a[:,1]=[95.,180.];a[:,2]=[90.,170.]
    a[1,1,0,2,1,1]=np.nan
    responses,eligible=period_responses(a)
    np.testing.assert_array_equal(eligible,[True,True,False])
    # axes GCM, SSP, eligible site, family, date/duration change
    np.testing.assert_array_equal(responses[0,0,0,0],[-20.,-15.])
    np.testing.assert_array_equal(responses[1,1,1,1],[-30.,-20.])

def test_fractional_arrivals_on_december_31_remain_in_sowing_year():
    values=np.array([0.,364.9,365.,365.9,366.,np.nan])
    np.testing.assert_array_equal(same_year_mask(values,1,2020),[True,True,True,True,False,False])
    np.testing.assert_array_equal(same_year_mask(values,1,2021),[True,True,False,False,False,False])
