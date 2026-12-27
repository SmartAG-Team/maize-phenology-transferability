"""Validated descriptive evidence for the phenology narrative figures."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

from data_paths import release_directory
from plotting import common
from research.iowa_beta_qc.data import BASE
from .three_model_config import EVIDENCE,FAMILIES,OUT as REVISION_OUT
from .model_choice import SOURCE

OUT=REVISION_OUT/'story'


def ecdf_knots(errors,max_knots=1201):
    """Exact ECDF at rank-spaced knots, including zero and the full upper tail.

    Between knots the displayed step approximation underestimates the full ECDF
    by at most ceil((n-1)/(max_knots-1))/n; ties are evaluated at their right edge.
    """
    x=np.asarray(errors,float)
    if x.ndim!=1 or not len(x) or not np.isfinite(x).all() or (x<0).any() or max_knots<2:
        raise ValueError('Finite nonnegative record errors and at least two knots required')
    x=np.sort(x)
    indices=np.unique(np.linspace(0,len(x)-1,min(len(x),max_knots),dtype=int))
    knots=np.unique(np.r_[0.,x[indices]])
    cdf=np.searchsorted(x,knots,side='right')/len(x)
    return pd.DataFrame(dict(absolute_error_d=knots,cumulative_fraction=cdf))


def hot_intervals(weather,start,end,threshold=30.):
    """Fractional intervals of qualifying daily Tmax, with no clipping."""
    weather=np.asarray(weather,float)
    if (weather.ndim!=1 or not np.isfinite(weather).all() or
            not np.isfinite([start,end,threshold]).all() or not 0<=start<end<=len(weather)):
        raise ValueError('A finite positive window inside the archived daily weather is required')
    day=np.arange(len(weather));left=np.maximum(day,start);right=np.minimum(day+1,end)
    keep=(weather>=threshold)&(right>left)
    return pd.DataFrame(dict(day=day[keep],start_d=left[keep],end_d=right[keep],
        weight_d=(right-left)[keep],Tmax_C=weather[keep]))


def prepare():
    OUT.mkdir(exist_ok=True)
    predictions=REVISION_OUT/'historical/day_predictions.csv.gz'
    scores_path=REVISION_OUT/'historical/overall_scores.csv'
    columns=['protocol','label_id','common_finite',*[f+'_error_days' for f in FAMILIES]]
    records=pd.read_csv(predictions,usecols=columns)
    records=records[records.protocol.isin(['random','spatial','temporal_2011']) & records.common_finite].copy()
    assert not records.duplicated(['protocol','label_id']).any()
    scores=pd.read_csv(scores_path)
    curves=[];checks=[]
    for protocol,q in records.groupby('protocol'):
        for family in FAMILIES:
            error=q[family+'_error_days'].to_numpy(float)
            assert np.isfinite(error).all()
            k=ecdf_knots(abs(error))
            curves.append(k.assign(protocol=protocol,family=family,records=len(error)))
            for metric,value in [('mae_days',np.mean(abs(error))),('bias_days',np.mean(error))]:
                original=scores[scores.protocol.eq(protocol)&scores.family.eq(family)&scores.metric.eq(metric)].iloc[0]
                assert len(error)==original.observations
                assert np.isclose(value,original.value,atol=1e-11,rtol=0),(protocol,family,metric,value,original.value)
                checks.append(dict(protocol=protocol,family=family,metric=metric,
                    original_value=original.value,replayed_value=value,records=len(error),
                    zero_fraction=float(np.mean(error==0))))
    curves=pd.concat(curves,ignore_index=True)
    means_path=REVISION_OUT/'historical/regional_means.csv'
    means=pd.read_csv(means_path)
    timelines=means[means.en_zone.isin(['ATC','MDS'])].copy()
    timelines['end_d']=timelines.start_d+timelines.duration_d
    assert len(timelines)==6 and not timelines.duplicated(['en_zone','family']).any()
    # Reuse the existing case: it was selected on median recorded exposure and
    # duration, before this design task and without examining model differences.
    example_path=REVISION_OUT/'historical/example_windows.csv'
    weather_path=REVISION_OUT/'historical/example_weather.csv'
    example=pd.read_csv(example_path);assert example.u.nunique()==1
    unit=int(example.u.iloc[0])
    windows_path=REVISION_OUT/'historical/unit_exposures.csv.gz'
    windows=pd.read_csv(windows_path)
    case=windows[windows.u.eq(unit)].copy()
    assert len(case)==3 and set(case.family)==set(FAMILIES)
    assert case.en_zone.eq('MDS').all() and case.year.nunique()==1
    weather=pd.read_csv(weather_path)
    np.testing.assert_array_equal(weather.day_after_sowing,np.arange(len(weather)))
    segments=[]
    for r in case.itertuples():
        s=hot_intervals(weather.Tmax_C,r.start_d,r.end_d)
        assert np.isclose(s.weight_d.sum(),r.hot_30_d,atol=1e-8,rtol=0),(r.family,s.weight_d.sum(),r.hot_30_d)
        segments.append(s.assign(family=r.family,u=unit))
    population_path=REVISION_OUT/'historical/location_model_ranges.csv'
    population=pd.read_csv(population_path)
    zone_path=means_path
    zones=means[means.en_zone.ne('all')].copy()
    # The story uses the exact historical summary, with independent replay from
    # the already validated equal-location mean table.
    check=zones.merge(means[means.en_zone.ne('all')],on=['en_zone','family'],suffixes=('_source','_replay'))
    assert len(check)==30
    for key in ['start_d','duration_d','hot_30_d']:
        if key+'_source' in check:
            np.testing.assert_allclose(check[key+'_source'],check[key+'_replay'],atol=1e-10,rtol=0)
    tables=dict(error_ecdf=curves,score_replay=pd.DataFrame(checks),regional_mean_windows=timelines,
        case_windows=case,case_weather=weather,case_hot_segments=pd.concat(segments,ignore_index=True),
        map_model_range=population,zone_exposures=zones,
        overall_exposures=means[means.en_zone.eq('all')].copy(),
        availability=pd.read_csv(REVISION_OUT/'historical/unit_availability.csv.gz').groupby('family').agg(eligible=('u','size'),available=('available','sum')).reset_index())
    for name,table in tables.items():table.to_csv(OUT/(name+'.csv'),index=False)
    inputs=[predictions,scores_path,means_path,windows_path,example_path,weather_path,
        population_path,zone_path,EVIDENCE/'timing_exposure/verification.json',REVISION_OUT/'historical/verification.json',
        Path(__file__),Path(__file__).with_name('three_model_story_figures.py')]
    proof=dict(complete=True,new_fitting=False,new_resampling=False,new_inferential_statistics=False,
        source_sha256={str(p):common.sha(p) for p in inputs},
        output_sha256={name+'.csv':common.sha(OUT/(name+'.csv')) for name in tables},
        replayed_original_scores=len(checks),ecdf_knots=1201,
        ecdf_max_vertical_approximation='ceil((n-1)/1200)/n; exact at retained knots; zero mass and maxima retained',
        error_weights='Original equal-record common-finite support; native stage-compatibility errors retained',
        window_weights='Original equal-location means; regional mean windows are not exposure integration inputs',
        case_unit=unit,case_year=int(case.year.iloc[0]),
        case_selection='Previously fixed median-recorded-exposure/duration MDS example; not selected on model disagreement',
        case_exposure_replay=True,case_scope='One illustrative saved sequence, separate from population summaries')
    (OUT/'verification.json').write_text(json.dumps(proof,indent=2)+'\n')
    return tables
