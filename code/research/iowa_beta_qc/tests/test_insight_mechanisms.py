"""Exact diagnostic identities must hold before any empirical interpretation."""

import numpy as np

from research.iowa_beta_qc.insight_mechanisms import interval_effects, heat_allocation, window_errors, window_effects

def test_translating_an_interval_and_widening_it_are_distinguished():
    moved=interval_effects(np.array([14.]),np.array([10.]),np.array([12.]),np.array([14.]),np.array([16.]))
    assert moved['mae_change'][0]==-2 and moved['center_mae'][0]==-2 and moved['width_mae'][0]==0
    wider=interval_effects(np.array([14.]),np.array([10.]),np.array([12.]),np.array([8.]),np.array([14.]))
    assert wider['mae_change'][0]==-2 and wider['center_mae'][0]==0 and wider['width_mae'][0]==-2

def test_symmetric_decomposition_reconstructs_mae_and_bias_changes():
    rng=np.random.default_rng(72);n=1000
    lo=rng.uniform(0,200,n);hi=lo+rng.uniform(0,30,n)
    ml=rng.uniform(0,200,n);mh=ml+rng.uniform(0,30,n);days=rng.uniform(0,230,n)
    result=interval_effects(days,lo,hi,ml,mh)
    np.testing.assert_allclose(result['center_mae']+result['width_mae'],result['mae_change'],atol=1e-12)
    np.testing.assert_allclose(result['center_bias']+result['width_bias'],result['bias_change'],atol=1e-12)

def test_correct_exposure_count_can_hide_the_wrong_hot_days():
    result=heat_allocation(np.array([[35.,10.,35.,10.]]),np.array([2.]),np.array([3.]),np.array([0.]),np.array([1.]),30)
    assert result['net_error'][0]==0 and result['extra'][0]==1 and result['missed'][0]==1
    assert result['gross'][0]==2 and result['cancelled'][0]==2

def test_fractional_hot_day_allocation_is_preserved():
    result=heat_allocation(np.array([[35.,10.,35.,10.]]),np.array([.5]),np.array([2.5]),np.array([.25]),np.array([1.5]),30)
    np.testing.assert_allclose([result[k][0] for k in ['extra','missed','net_error','gross','cancelled']],
        [.5,.25,.25,.75,.5])

def test_boundary_mae_separates_common_shift_from_duration_error():
    ds=np.array([5.,-5.,-2.,8.]);de=np.array([5.,5.,7.,-3.])
    result=window_errors(ds,de)
    np.testing.assert_allclose(result['boundary_mae'],np.maximum(abs(result['shift']),abs(result['duration'])/2))
    assert result['shift'][0]==5 and result['duration'][0]==0
    assert result['shift'][1]==0 and result['duration'][1]==10

def test_window_position_and_duration_contributions_sum_to_boundary_mae_change():
    result=window_effects(np.array([5.,0.,7.]),np.array([0.,10.,-4.]),
        np.array([3.,0.,2.]),np.array([0.,4.,6.]))
    np.testing.assert_allclose(result['position_contribution']+result['duration_contribution'],result['mae_change'])
    assert result['position_contribution'][0]==-2 and result['duration_contribution'][0]==0
    assert result['position_contribution'][1]==0 and result['duration_contribution'][1]==-3
