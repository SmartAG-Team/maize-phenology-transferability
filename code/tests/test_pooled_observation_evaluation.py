"""The publication evaluates the combined cohort without provider strata."""
import numpy as np
import pandas as pd


def test_phenology_outputs_do_not_create_provider_performance_tables():
    from research.earths_future_revision.two_model_statistics import _phenology
    records=pd.DataFrame(dict(protocol=['spatial']*3,source=['A','A','B'],
        common_two=[True]*3,stage=['R1']*3,weather_cell=['a','b','c'],
        T_error_days=[2.,4.,12.],linear_MLP_error_days=[1.,2.,3.]))
    result=_phenology(records,replicates=0,seed=7)
    assert not {'phenology_source_scores','phenology_source_gains'}.intersection(result)
    primary=result['phenology_scores'].query("metric=='mae_days'").set_index('family')
    np.testing.assert_allclose(primary.loc[['T','linear_MLP'],'value'],[6.,2.])


def test_exposure_sensitivities_remain_pooled_with_multiple_providers():
    from research.earths_future_revision.two_model_statistics import _exposure_stats
    from research.earths_future_revision.two_model_config import ZONES
    rows=[]
    for i,(provider,linear,residual) in enumerate([('A',2.,1.),('A',4.,2.),('B',12.,3.)]):
        row=dict(protocol='spatial',threshold_c=30,location_id=str(i),source=provider,
                 weather_cell=str(i),en_zone=ZONES[0],latitude=45.+i,longitude=10.+i,
                 x_m=100000.*i,y_m=100000.*i)
        for outcome in ['exposure','flowering','milk','duration']:
            row['T_'+outcome+'_error_days']=linear
            row['linear_MLP_'+outcome+'_error_days']=residual
        rows.append(row)
    result=_exposure_stats(pd.DataFrame(rows),replicates=0,seed=7)
    weights=result['evaluation_weight_gains']
    assert set(weights.source)=={'all'}
    assert set(weights.policy)=={'equal_record','equal_location','equal_zone'}
    primary=result['exposure_scores'].query("outcome=='exposure' and metric=='mae_days'").set_index('family')
    np.testing.assert_allclose(primary.loc[['T','linear_MLP'],'value'],[6.,2.])


def test_robustness_rows_need_only_pooled_weighting_and_spatial_blocks():
    from research.earths_future_revision.two_model_supplement_figures import robustness_rows
    weights=pd.DataFrame([dict(protocol=p,threshold_c=30,metric='gain_days',source='all',policy=w,
                               value=.3,low=.2,high=.4,locations=10,sequences=20)
        for p in ['spatial','temporal_2011'] for w in ['equal_record','equal_location','equal_zone']])
    blocks=pd.DataFrame([dict(protocol=p,threshold_c=30,metric='gain_days',block_km=km,
                             origin_fraction=origin,value=.3,low=.2,high=.4,locations=10,sequences=20)
        for p in ['spatial','temporal_2011'] for km in [50,100] for origin in [0.,.5]])
    rows=robustness_rows(dict(evaluation_weight_gains=weights,block_gains=blocks))
    assert len(rows)==14
    assert set(rows.display_order)==set(range(7))
    assert not rows.display_label.str.contains('source|DWD|C2D2',case=False).any()


def test_manuscript_build_does_not_invoke_legacy_provider_comparisons():
    from contextlib import ExitStack
    from unittest.mock import patch
    from research.earths_future_revision.manuscript_revision import build_content
    blocked=['source_balance_publication.integrate','three_model_statistics.prepare',
             'three_model_climate.prepare']
    with ExitStack() as stack:
        for name in blocked:
            stack.enter_context(patch('research.earths_future_revision.'+name,
                side_effect=AssertionError('Legacy comparison must not run')))
        article,supplement=build_content()
    assert article['published_families']==['T','linear_MLP']
    assert len(supplement['tables'])==5
    assert supplement['tables'][-1]['caption'].startswith('Table S5. Transferred')
    assert supplement['tables'][1]['headers']==['Code','Environmental zone']
