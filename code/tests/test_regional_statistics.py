"""Paired regional inference preserves the sampling unit and contrast family."""
import numpy as np
import pandas as pd
import pytest

from research.earths_future_revision import regional_statistics as rs


def test_simultaneous_bands_use_joint_standardized_deviations():
    point=np.array([0.,0.,5.])
    draws=np.array([[-2.,-4.,5.],[-1.,-2.,5.],[1.,2.,5.],[2.,4.,5.]])
    out=rs.simultaneous_bands(point,draws)
    np.testing.assert_allclose(out['low'],[-2.,-4.,5.])
    np.testing.assert_allclose(out['high'],[2.,4.,5.])
    assert out['family_size']==3


def test_regional_means_give_locations_equal_weight():
    frame=pd.DataFrame({'en_zone':['ATC','ATC','MDS','MDS'],
        'weather_cell':['a','b','c','d']})
    values=np.array([[0.,1.],[2.,1.],[8.,3.],[12.,3.]])
    point,draws,keys=rs.regional_draws(frame,values,replicates=30,seed=7)
    np.testing.assert_allclose(point,[1.,1.,10.,3.])
    assert keys==[('ATC',0),('ATC',1),('MDS',0),('MDS',1)]
    assert draws.shape==(30,4)
    assert np.all(draws[:,1]==1.) and np.all(draws[:,3]==3.)


def test_region_interactions_subtract_the_same_bootstrap_draw():
    keys=[('ATC',0),('ATC',1),('MDS',0),('MDS',1)]
    point=np.array([1.,2.,5.,7.])
    draws=np.array([[0.,1.,4.,5.],[2.,3.,6.,8.]])
    p,d,k=rs.interaction_draws(point,draws,keys,reference='ATC')
    np.testing.assert_array_equal(p,[4.,5.])
    np.testing.assert_array_equal(d,[[4.,4.],[4.,5.]])
    assert k==[('MDS',0),('MDS',1)]


def test_spatial_blocks_never_split_a_weather_cell():
    frame=pd.DataFrame({'weather_cell':['a','a','b'],
        'latitude':[50.,50.01,40.], 'longitude':[8.,8.01,-5.]})
    blocks=rs.spatial_blocks(frame,width_km=50,offset_fraction=.5)
    assert blocks[0]==blocks[1]
    assert blocks[0]!=blocks[2]


def test_misaligned_or_nonfinite_resampling_inputs_are_rejected():
    frame=pd.DataFrame({'en_zone':['ATC','MDS'],'weather_cell':['a','b']})
    with pytest.raises(ValueError,match='Aligned finite'):
        rs.regional_draws(frame,np.array([[1.],[np.nan]]),replicates=10)
    with pytest.raises(ValueError,match='bootstrap'):
        rs.simultaneous_bands(np.array([1.]),np.array([[1.]]))
