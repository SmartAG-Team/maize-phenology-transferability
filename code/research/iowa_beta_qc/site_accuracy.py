"""Out-of-sample MAE at archived observation coordinates, with matched support."""

from data_paths import release_directory, resolve_legacy_path

from data_paths import dataset_file

from simulation.provenance import verify_recorded_hash

from pathlib import Path

import json

import numpy as np

import pandas as pd

from .data import BASE, ROOT, sha

from .published_models import FAMILIES

OUT=ROOT/'data/simulation_results/iowa_site_accuracy_20261031'

def summarize_locations(records):
    keys=['source','latitude','longitude']
    q=records.copy()
    q['latitude']=q.latitude.round(6);q['longitude']=q.longitude.round(6)
    grouped=q.groupby(keys,sort=True,dropna=False)
    support=grouped.agg(observations=('label_id','size'),years=('year','nunique'),stages=('stage','nunique'),
        first_year=('year','min'),last_year=('year','max'),input_sites=('input_site','nunique'),
        en_zone=('en_zone','first'),weather_cells=('weather_cell','nunique')).reset_index()
    if not grouped.en_zone.nunique().eq(1).all():raise ValueError('Observation coordinates cross environmental zones')
    support['location_id']=[f'{s}:{lat:.6f}:{lon:.6f}' for s,lat,lon in support[keys].itertuples(index=False,name=None)]
    rows=[]
    for family in FAMILIES:
        errors=grouped[family+'_error_days'].agg(mae=lambda v:v.abs().mean(),bias='mean').reset_index()
        row=support.merge(errors,on=keys,validate='one_to_one');row['family']=family;row['unit']='d';rows.append(row)
    return pd.concat(rows,ignore_index=True)

def build(base=BASE,out=OUT):
    base,out=release_directory(base),resolve_legacy_path(out);out.mkdir(parents=True,exist_ok=True)
    paths=[base/'analysis/day_predictions.csv.gz',(dataset_file(base, 'labels.csv.gz')),(dataset_file(base, 'units.csv.gz'))]
    use=['label_id','u','protocol','source','weather_cell','common_finite',*[f+'_error_days' for f in FAMILIES]]
    q=pd.read_csv(paths[0],usecols=use);q=q[q.protocol.eq('spatial')&q.common_finite].copy()
    if not q.label_id.is_unique:raise ValueError('Spatial test observations must be unique')
    labels=pd.read_csv(paths[1],usecols=['label_id','lat','lon','year','stage','en_zone']).rename(columns={'lat':'latitude','lon':'longitude'})
    units=pd.read_csv(paths[2],usecols=['u','input_site'])
    n=len(q);q=q.merge(labels,on='label_id',validate='one_to_one').merge(units,on='u',validate='many_to_one')
    if len(q)!=n or q[['latitude','longitude']].isna().any().any():raise ValueError('Location join lost observations')
    if not np.isfinite(q[[f+'_error_days' for f in FAMILIES]]).all().all():raise ValueError('Models must share finite records')
    scores=summarize_locations(q)
    scores['coordinate_basis']=np.where(scores.source.eq('DWD'),'Packaged DWD mapped observation coordinate','Reported C2D2 EEA 10-km grid-cell centre')
    scores.to_csv(out/'site_scores.csv',index=False)
    keys=['location_id','source','latitude','longitude','observations','years','stages','input_sites','en_zone']
    delta=scores.pivot(index=keys,columns='family',values='mae').reset_index();delta.columns.name=None
    delta['mlp_minus_beta_mae']=delta.residual_MLP-delta.nonlinear_T
    delta.to_csv(out/'location_contrasts.csv',index=False)
    summaries=[]
    for minimum in [1,5,10,20]:
        selected=delta[delta.observations.ge(minimum)]
        for source,frame in [('all',selected),*list(selected.groupby('source',sort=True))]:
            d=frame.mlp_minus_beta_mae
            summaries.append(dict(minimum_observations=minimum,source=source,locations=len(frame),
                improved=int(d.lt(0).sum()),unchanged=int(d.eq(0).sum()),worsened=int(d.gt(0).sum()),
                improved_fraction=float(d.lt(0).mean()),mean_change_d=float(d.mean()),median_change_d=float(d.median()),
                percentile25_d=float(d.quantile(.25)),percentile75_d=float(d.quantile(.75))))
    pd.DataFrame(summaries).to_csv(out/'support_sensitivity.csv',index=False)
    metadata=delta.groupby('source').agg(locations=('location_id','size'),observations=('observations','sum'),
        median_observations=('observations','median'),minimum_observations=('observations','min')).reset_index()
    metadata.to_csv(out/'source_support.csv',index=False)
    # Independently reconstruct each published overall MAE by observation weighting.
    raw=pd.read_csv(base/'analysis/day_overall.csv');checks=[]
    for family,frame in scores.groupby('family'):
        estimate=np.average(frame.mae,weights=frame.observations)
        reference=raw[raw.protocol.eq('spatial')&raw.family.eq(family)&raw.metric.eq('mae_days')].value.iloc[0]
        if not np.isclose(estimate,reference,atol=1e-10,rtol=0):raise ValueError('Location aggregation changes overall MAE')
        checks.append(dict(family=family,reconstructed_mae_d=float(estimate),reference_mae_d=float(reference)))
    pd.DataFrame(checks).to_csv(out/'pooled_reconstruction.csv',index=False)
    paths.append(base/'analysis/day_overall.csv')
    proof=dict(complete=True,records=n,locations=delta.location_id.nunique(),families=list(FAMILIES),protocol='spatial',
        grouping='Observation source and archived latitude/longitude rounded to six decimals; coincident records pooled',
        coordinate_precision='DWD packaged mapped coordinates; C2D2 reported EEA 10-km grid centres; not field GPS',
        estimand='Equal-record MAE within each location, pooling its available stages and years; location comparisons use identical records',
        source_sha256={str(p):sha(p) for p in [*paths,Path(__file__)]},
        output_sha256={p.name:sha(p) for p in out.glob('*.csv')})
    (out/'verification.json').write_text(json.dumps(proof,indent=2)+'\n')
    return proof

def evidence(out=OUT):
    out=resolve_legacy_path(out);proof=json.loads((out/'verification.json').read_text())
    if not proof['complete']:raise ValueError('Incomplete observation-location analysis')
    for path,h in proof['source_sha256'].items():
        if not verify_recorded_hash(path, h):raise ValueError('Location-analysis input changed: '+path)
    for name,h in proof['output_sha256'].items():
        if not verify_recorded_hash(out / name, h):raise ValueError('Location-analysis output changed: '+name)
    return proof

if __name__=='__main__':print(json.dumps(build(),indent=2))
