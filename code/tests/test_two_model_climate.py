"""Selected two-model climate support and averaging remain exact."""
import numpy as np
import pandas as pd
import pytest


def test_two_model_support_does_not_keep_other_models_missingness():
    from research.earths_future_revision.two_model_climate import summarize
    x=np.ones((2,3,2,3,2,3))
    x[:,1]=3.;x[:,2]=5.
    x[0,2,0,1,1,0]=np.nan
    sites=pd.DataFrame(dict(weather_cell=['a','b','c'],en_zone=['ATC','MDS','MDS']))
    result=summarize(x,sites,gcms=['g1','g2'])
    assert result['site_support'].used_pair.tolist()==[True,False,True]
    q=result['regional_ensemble_responses'].query("scenario=='ssp585' and en_zone=='all'")
    assert q.sites.eq(2).all() and q.change_d.eq(4.).all()
    assert set(q.family)=={'T','linear_MLP'}
    effects=result['correction_effects'].query("scenario=='ssp585' and en_zone=='all'")
    assert effects.future_difference_d.eq(0).all()
