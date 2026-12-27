"""Location summaries preserve source grain and average absolute errors."""

import pandas as pd

from research.iowa_beta_qc.site_accuracy import summarize_locations

from research.iowa_beta_qc.published_models import FAMILIES

def test_coincident_records_pool_within_source_without_signed_cancellation():
    frame=pd.DataFrame(dict(source=['DWD']*3+['C2D2'],latitude=[50.]*4,longitude=[10.]*4,
        label_id=['a','b','c','d'],year=[2020,2020,2021,2020],stage=['VE','R1','VE','V1'],
        input_site=['station1','station1','station2','trial1'],en_zone=['CON']*4,weather_cell=['cell']*4))
    for family in FAMILIES:frame[family+'_error_days']=[1.,-3.,2.,0.]
    result=summarize_locations(frame)
    assert len(result)==10
    row=result[result.family.eq('nonlinear_T')&result.source.eq('DWD')].iloc[0]
    assert row.observations==3 and row.input_sites==2 and row.years==2 and row.stages==2
    assert row.mae==2. and row.bias==0.
    row=result[result.family.eq('nonlinear_T')&result.source.eq('C2D2')].iloc[0]
    assert row.observations==1 and row.mae==0.
