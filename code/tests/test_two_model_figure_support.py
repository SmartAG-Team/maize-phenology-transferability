"""A map must distinguish unavailable predictions from a genuine error tie."""
import pandas as pd
import pytest

from research.earths_future_revision.two_model_figures import exposure_map_support


def _tables():
    rows=[]
    for u,location in enumerate(['a','b','c']):
        for stage,date in [('R1',10),('R3',20)]:
            rows.append(dict(u=u,location_id=location,source='DWD',weather_cell=location,
                en_zone='CON',latitude=50+u,longitude=10,protocol='spatial',stage=stage,
                elapsed_days=date,monotonic_adjusted=False))
    return dict(day_predictions=pd.DataFrame(rows),
        location_errors=pd.DataFrame([dict(location_id=location,gain=gain,nseq=1,
            protocol='spatial',threshold_c=30,outcome='exposure') for location,gain in [('a',0.),('b',.2)]]),
        window_support=pd.DataFrame([dict(protocol='spatial',threshold_c=30,
            observed_available=3,locations=2)]))


def test_observed_location_without_predictions_is_separate_from_tie():
    mapped=exposure_map_support(_tables()).set_index('location_id')
    assert mapped.status.to_dict()=={'a':'Tied','b':'Scored gain','c':'Unavailable'}
    assert mapped.loc['c','recorded_windows']==1
    assert pd.isna(mapped.loc['c','gain'])


def test_map_rejects_disagreement_with_verified_observation_support():
    tables=_tables();tables['window_support'].loc[0,'observed_available']=4
    with pytest.raises(ValueError,match='Observed map support'):
        exposure_map_support(tables)
