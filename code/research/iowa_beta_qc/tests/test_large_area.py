import numpy as np

import pytest

from research.iowa_beta_qc.large_area import intervene, symmetric_response

def test_independent_temperature_context_interventions():
 w=np.array([[[10.,20.,12.],[12.,23.,13.]]],dtype=np.float32);c=np.array([[8.,10.,.1,.9,12]],dtype=np.float32)
 beforew=w.copy();beforec=c.copy();x,y=intervene(w,c,2,2)
 np.testing.assert_array_equal(w,beforew);np.testing.assert_array_equal(c,beforec)
 np.testing.assert_allclose(x[:,:,:2],w[:,:,:2]+2);np.testing.assert_array_equal(x[:,:,2],w[:,:,2])
 np.testing.assert_array_equal(x[:,:,1]-x[:,:,0],w[:,:,1]-w[:,:,0]);np.testing.assert_array_equal(y[:,1:],c[:,1:]);assert y[0,0]==10

def test_pure_context_has_no_weather_change():
 w=np.ones((2,10,3),dtype=np.float32);c=np.ones((2,5),dtype=np.float32)
 x,y=intervene(w,c,0,2);np.testing.assert_array_equal(x,w);assert (y[:,0]==3).all()

def test_interaction_split_and_identity():
 result=symmetric_response([10,20],[8,16],[13,25],[9,24])
 np.testing.assert_allclose(result,[[-2,3,-1,-3,2],[-4,5,4,-2.5,6.5]])
 np.testing.assert_allclose(result[:,3]+result[:,4],result[:,2])

def test_no_climate_response_for_thermal_model():
 result=symmetric_response([20,30],[15,23],[20,30],[15,23]);np.testing.assert_array_equal(result[:,4],0)

@pytest.mark.parametrize('args',[(np.ones((1,2)),np.ones((1,5)),0,0),(np.ones((1,2,3)),np.ones((2,5)),0,0)])
def test_invalid_native_shapes_rejected(args):
 with pytest.raises(ValueError):intervene(*args)

def test_nonfinite_not_silently_averaged():
 with pytest.raises(ValueError):symmetric_response([1],[2],[np.nan],[4])

def test_misaligned_scenarios_rejected():
 with pytest.raises(ValueError):symmetric_response([1],[2,3],[4],[5])
