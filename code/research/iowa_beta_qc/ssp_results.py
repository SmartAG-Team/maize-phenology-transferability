"""Complete-cohort SSP contrasts and independently inspectable denominators."""

from data_paths import resolve_legacy_path

from simulation.provenance import verify_recorded_hash

from pathlib import Path

import json

import numpy as np

import pandas as pd

from . import STAGES

from simulation.calibration import FAMILIES

from .data import sha

from .ssp_climate import OUT, RAW, MODELS, SCENARIOS, HISTORICAL, FUTURE

from .ssp_analysis import period_responses, climate_year

def same_year_mask(arrivals,sowing_doy,year):
    """Include fractional arrivals through 31 December; exclude 1 January."""
    arrivals=np.asarray(arrivals)
    days=pd.Timestamp(year=year,month=12,day=31).dayofyear
    return np.isfinite(arrivals) & (arrivals>=0) & (arrivals < days-np.asarray(sowing_doy)+1)

def summarize(out=OUT):
    out=resolve_legacy_path(out);sites=pd.read_csv(out/'sites.csv')
    x=np.full((len(MODELS),3,20,len(sites),len(FAMILIES),2),np.nan,np.float32)
    availability=[];hashes={};climate=[];qc=[]
    for mi,model in enumerate(MODELS):
        for pi,(scenario,years) in enumerate([('historical',HISTORICAL),('ssp245',FUTURE),('ssp585',FUTURE)]):
            climate_annual=[]
            for yi,year in enumerate(years):
                path=out/'predictions'/f'{model}_{scenario}_{year}.npz'
                receipt=json.loads(path.with_suffix('.json').read_text())
                if not receipt['complete'] or not verify_recorded_hash(path, receipt['sha256']):raise ValueError('Invalid prediction archive')
                hashes[str(path)]=sha(path)
                days_in_year=366 if pd.Timestamp(year=year,month=12,day=31).dayofyear==366 else 365
                with np.load(path) as a:
                    if not np.array_equal(a['weather_cell'],sites.weather_cell):raise ValueError('Site order changed')
                    if not np.array_equal(a['stage_order'],STAGES):raise ValueError('Stage order changed')
                    for fi,family in enumerate(FAMILIES):
                        predictions=a[family]
                        x[mi,pi,yi,:,fi,:]=predictions[:,[STAGES.index('VT'),STAGES.index('R6')]]
                        for hi,stage in enumerate(STAGES):
                            finite=np.isfinite(predictions[:,hi]);same_year=same_year_mask(predictions[:,hi],sites.sowing_doy.to_numpy(),year)
                            availability.append(dict(gcm=model,scenario=scenario,year=year,family=family,stage=stage,
                                sites=len(sites),finite_sites=int(finite.sum()),same_year_sites=int(same_year.sum())))
                dates,temp,cells,digest=climate_year(model,scenario,year)
                at=pd.Index(cells).get_indexer(sites.gddp_cell)
                # Ensemble climatology uses complete calendar years, not crop windows.
                climate_annual.append(np.mean(temp[at],axis=(1,2)))
                qc.append(dict(gcm=model,scenario=scenario,year=year,
                    reversed_extrema_count=int((temp[:,:,0]>temp[:,:,1]).sum()),
                    maximum_reversal_C=float(max(0,np.nanmax(temp[:,:,0]-temp[:,:,1])))))
            annual=np.stack(climate_annual)
            climate.append(dict(gcm=model,scenario=scenario,period='1995–2014' if pi==0 else '2041–2060',
                                mean_temperature_C=float(np.mean(annual))))
    response,eligible=period_responses(x)
    primary_sites=sites[eligible].copy();primary_sites.to_csv(out/'complete_sites.csv',index=False)
    np.savez_compressed(out/'period_schedules.npz',schedules=x,sites=sites.weather_cell.to_numpy(str),
                        gcms=MODELS,periods=['historical','ssp245','ssp585'],families=FAMILIES,endpoints=['VT','R6'])
    rows=[];cells=[]
    # The primary estimate uses all 20 years at identical sites under every condition.
    for mi,model in enumerate(MODELS):
        for si,scenario in enumerate(SCENARIOS):
            for fi,family in enumerate(FAMILIES):
                for ei,metric in enumerate(['R6_date_change','VT_R6_duration_change']):
                    values=response[mi,si,:,fi,ei]
                    rows.append(dict(gcm=model,scenario=scenario,family=family,metric=metric,
                                     en_zone='all',value=float(values.mean()),sites=len(values),unit='d'))
                    for zone,cohort in primary_sites.groupby('en_zone'):
                        mask=primary_sites.en_zone.eq(zone).to_numpy()
                        rows.append(dict(gcm=model,scenario=scenario,family=family,metric=metric,
                                         en_zone=zone,value=float(values[mask].mean()),sites=int(mask.sum()),unit='d'))
                    cells.append(pd.DataFrame(dict(gcm=model,scenario=scenario,family=family,metric=metric,
                                                  weather_cell=primary_sites.weather_cell.to_numpy(),value=values)))
    detailed=pd.DataFrame(rows);detailed.to_csv(out/'gcm_responses.csv',index=False)
    pd.concat(cells,ignore_index=True).to_csv(out/'site_responses.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    summary=detailed.groupby(['scenario','family','metric','en_zone'],sort=False).agg(
        value=('value','mean'),minimum=('value','min'),maximum=('value','max'),
        climate_models=('gcm','nunique'),sites=('sites','first')).reset_index()
    summary['unit']='d';summary.to_csv(out/'ensemble_responses.csv',index=False)
    comparison=[]
    for scenario in SCENARIOS:
        for metric in ['R6_date_change','VT_R6_duration_change']:
            q=summary[summary.en_zone.eq('all')&summary.scenario.eq(scenario)&summary.metric.eq(metric)]
            widths=q.maximum-q.minimum
            comparison.append(dict(scenario=scenario,metric=metric,
                range_across_phenology_model_means_d=float(q.value.max()-q.value.min()),
                minimum_within_model_GCM_range_d=float(widths.min()),
                median_within_model_GCM_range_d=float(widths.median()),
                maximum_within_model_GCM_range_d=float(widths.max())))
    pd.DataFrame(comparison).to_csv(out/'comparison_ranges.csv',index=False)
    pd.DataFrame(availability).to_csv(out/'prediction_availability.csv',index=False)
    pd.DataFrame(climate).to_csv(out/'climate_summary.csv',index=False)
    pd.DataFrame(qc).to_csv(out/'weather_quality.csv',index=False)
    coverage=sites.groupby('en_zone').size().rename('all_sites').to_frame()
    coverage['complete_sites']=primary_sites.groupby('en_zone').size()
    coverage=coverage.fillna(0).astype(int);coverage.to_csv(out/'zone_coverage.csv')
    # Complete baseline maturity within the sowing year is a separate sensitivity.
    masks=[same_year_mask(x[:,0,yi,:,:,1],sites.sowing_doy.to_numpy()[None,:,None],year) for yi,year in enumerate(HISTORICAL)]
    same_year=eligible & np.stack(masks).all(axis=(0,1,3))
    np.savez_compressed(out/'response_arrays.npz',responses=response,eligible=eligible,same_year=same_year,
                        sites=sites.weather_cell.to_numpy(str),families=FAMILIES,gcms=MODELS)
    sensitivity=[]
    for mi,model in enumerate(MODELS):
        for si,scenario in enumerate(SCENARIOS):
            for fi,family in enumerate(FAMILIES):
                for ei,metric in enumerate(['R6_date_change','VT_R6_duration_change']):
                    values=response[mi,si,same_year[eligible],fi,ei]
                    sensitivity.append(dict(gcm=model,scenario=scenario,family=family,metric=metric,
                        sites=len(values),value=float(values.mean()) if len(values) else None,unit='d'))
    pd.DataFrame(sensitivity).to_csv(out/'same_year_sensitivity.csv',index=False)
    proof=dict(complete=True,all_sites=len(sites),complete_sites=int(eligible.sum()),
               same_year_sites=int(same_year.sum()),climate_models=list(MODELS),scenarios=list(SCENARIOS),
               years_per_period=20,source_prediction_sha256=hashes,
               results_sha256={p.name:sha(p) for p in out.iterdir() if p.suffix in ['.csv','.npz']},
               method='Equal-year means within period; future minus historical; equal weather-cell and GCM weights',
               uncertainty='Individual GCM responses and ensemble range, not confidence limits',
               missing_predictions='Unresolved arrivals remain missing; identical complete site cohort for all timing contrasts')
    (out/'results_verification.json').write_text(json.dumps(proof,indent=2)+'\n')
    print('SSP results',proof['all_sites'],proof['complete_sites'],proof['same_year_sites'])
    print(summary[summary.en_zone.eq('all')].to_string(index=False))
    return proof

if __name__=='__main__':summarize()
