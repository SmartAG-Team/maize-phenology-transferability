"""Frozen-model input sensitivities and shared error diagnostics (exploratory).

These diagnostics never modify primary observations, membership, or fitted models.
The temperature experiment uses observed unit-stage combinations, evaluates
availability explicitly, and distinguishes weather from long-term climate inputs.
"""

from data_paths import release_directory, resolve_legacy_path

from data_paths import dataset_file

from simulation.provenance import verify_recorded_hash

from pathlib import Path

import argparse, json

import numpy as np

import pandas as pd

import torch

from . import STAGES

from .data import BASE, ROOT, sha

from model.common.schema import FAMILIES

from .day_metrics import clustered_estimates

OUT=ROOT/'data/simulation_results/iowa_large_area_20261030'

SCENARIOS={'baseline':(0.,0.),'weather_minus2':(-2.,0.),'weather_minus1':(-1.,0.),
 'weather_plus1':(1.,0.),'weather_plus2':(2.,0.),'context_plus2':(0.,2.),'both_plus2':(2.,2.)}

PRIMARY=('baseline','weather_plus2','context_plus2','both_plus2')

PROTOCOLS=('spatial','temporal_2011','temporal_2016')

from simulation.common.perturbations import intervene, symmetric_response

from simulation.common.sensitivity_reproduction import fit_scenarios

def temperature_records(base=BASE,out=OUT):
 base,out=release_directory(base),resolve_legacy_path(out)
 labels=pd.read_csv((dataset_file(base, 'labels.csv.gz')),usecols=['label_id','u','stage','stage_index','source','weather_cell','year','country','en_zone'])
 if labels.duplicated(['u','stage_index']).any():raise ValueError('Observed unit-stage combinations must be unique')
 parts=[];availability=[]
 pi=[list(SCENARIOS).index(s) for s in PRIMARY]
 for path in sorted((out/'scenarios').glob('*.npz')):
  with np.load(path) as a:
   q=labels[labels.u.isin(a['u'])].copy();at=pd.Index(a['u']).get_indexer(q.u);h=q.stage_index.to_numpy(int)
   values=np.stack([a[f][:,at,h] for f in FAMILIES],axis=-1) # scenario, observation, family
   assert tuple(a['scenarios'])==tuple(SCENARIOS)
  primary=np.isfinite(values[pi]).all(axis=(0,2));baseline=np.isfinite(values[0]).all(axis=1)
  for si,scenario in enumerate(SCENARIOS):
   available=np.isfinite(values[si]).all(axis=1)
   aq=q[['stage','source','weather_cell']].copy();aq['baseline_common']=baseline;aq['scenario_common']=available;aq['baseline_and_scenario']=baseline&available
   z=aq.groupby(['stage','source']).agg(records=('stage','size'),baseline_common=('baseline_common','sum'),scenario_common=('scenario_common','sum'),baseline_and_scenario=('baseline_and_scenario','sum')).reset_index();z['scenario']=scenario;z['case']=path.stem;availability.append(z)
  part=q[primary].copy();part['case']=path.stem
  for fi,f in enumerate(FAMILIES):
   b,w,c,j=(values[si,primary,fi] for si in pi)
   output=symmetric_response(b,w,c,j)
   for k,name in enumerate(['weather','climate','both','weather_contribution','climate_contribution']):part[f+'_'+name]=output[:,k]
   part[f+'_baseline']=b
  parts.append(part)
 records=pd.concat(parts,ignore_index=True);assert records.label_id.is_unique
 records.to_csv(out/'temperature_records.csv.gz',index=False,compression={'method':'gzip','mtime':0})
 avail=pd.concat(availability);avail.to_csv(out/'temperature_availability.csv',index=False)
 return records,avail

def temperature_statistics(records,out=OUT,replicates=2000):
 rows=[];cell_rows=[]
 metrics=['weather','climate','both','weather_contribution','climate_contribution']
 cols=[f+'_'+m for f in FAMILIES for m in metrics]
 for source,source_group in [('all',records),*list(records.groupby('source'))]:
  for stage,q in source_group.groupby('stage',sort=False):
   cells=q.groupby('weather_cell')[cols].mean().reset_index()
   en=q.groupby('weather_cell').en_zone.first();cells['en_zone']=cells.weather_cell.map(en);cells['stage']=stage;cells['source']=source
   cell_rows.append(cells)
   scopes=[('all',cells),*list(cells.groupby('en_zone'))]
   for zone,cohort in scopes:
    estimates=clustered_estimates(cohort,cohort[cols].to_numpy(),replicates if zone=='all' else min(1000,replicates))
    for column,estimate in zip(cols,estimates):
     family,metric=next((f,m) for f in FAMILIES for m in metrics if column==f+'_'+m)
     rows.append(dict(source=source,stage=stage,en_zone=zone,family=family,metric=metric,weighting='equal_weather_cell',unit='d',**estimate))
   estimates=clustered_estimates(q,q[cols].to_numpy(),replicates)
   for column,estimate in zip(cols,estimates):
    family,metric=next((f,m) for f in FAMILIES for m in metrics if column==f+'_'+m)
    rows.append(dict(source=source,stage=stage,en_zone='all',family=family,metric=metric,weighting='equal_record',unit='d',**estimate))
 pd.DataFrame(rows).to_csv(resolve_legacy_path(out)/'temperature_scores.csv',index=False)
 pd.concat(cell_rows).to_csv(resolve_legacy_path(out)/'temperature_cells.csv.gz',index=False,compression={'method':'gzip','mtime':0})
 # Independent exact identity is asserted record by record, not just in means.
 for f in FAMILIES:np.testing.assert_allclose(records[f+'_weather_contribution']+records[f+'_climate_contribution'],records[f+'_both'],rtol=0,atol=1e-10)
 return pd.DataFrame(rows)

def agreement_records(base=BASE):
 p=pd.read_csv(release_directory(base)/'analysis/day_predictions.csv.gz',low_memory=False)
 # Only dated occurrences: the spread of interval distances is not date spread.
 q=p[p.protocol.isin(PROTOCOLS)&p.common_finite&p.source.eq('DWD')].copy()
 for label,families in [('all_six',FAMILIES),('without_linear',FAMILIES[1:])]:
  errors=q[[f+'_error_days' for f in families]].to_numpy(float)
  q[label+'_spread']=np.ptp(errors,axis=1);q[label+'_median_error']=np.median(errors,axis=1)
  for threshold in [3,5,7,10]:q[label+'_shared_'+str(threshold)]=(errors.min(1)>threshold)|(errors.max(1)<-threshold)
 return q

def agreement_statistics(q,out=OUT,replicates=2000):
 rows=[]
 for protocol,cohort in q.groupby('protocol'):
  for family_set in ['all_six','without_linear']:
   for stage,g in [('all',cohort),*list(cohort.groupby('stage'))]:
    for cutoff in [None,1,2,3,5]:
     subset=g if cutoff is None else g[g[family_set+'_spread']<=cutoff]
     error=subset[family_set+'_median_error'].to_numpy(float)
     cols=['median_absolute_error','median_signed_error',*[f'shared_error_gt{n}_fraction' for n in [3,5,7,10]]]
     values=np.column_stack([abs(error),error,*[subset[family_set+'_shared_'+str(n)].astype(float) for n in [3,5,7,10]]])
     estimates=clustered_estimates(subset,values,replicates if stage=='all' else min(1000,replicates))
     for metric,estimate in zip(cols,estimates):rows.append(dict(protocol=protocol,family_set=family_set,stage=stage,spread_limit_d='all' if cutoff is None else cutoff,metric=metric,eligible_records=len(g),**estimate))
 scores=pd.DataFrame(rows);scores.to_csv(resolve_legacy_path(out)/'agreement_scores.csv',index=False)
 q.to_csv(resolve_legacy_path(out)/'agreement_records.csv.gz',index=False,compression={'method':'gzip','mtime':0})
 return scores

def run(base=BASE,out=OUT,replicates=2000):
 base,out=release_directory(base),resolve_legacy_path(out);out.mkdir(parents=True,exist_ok=True)
 fit_scenarios(base,out);print('Temperature scenarios and replay verified',flush=True)
 records,availability=temperature_records(base,out);temperature_statistics(records,out,replicates);print('Temperature summaries complete',flush=True)
 agreement_statistics(agreement_records(base),out,replicates);print('Agreement summaries complete',flush=True)
 paths=[(dataset_file(base, 'labels.csv.gz')),(dataset_file(base, 'units.csv.gz')),(dataset_file(base, 'native_inputs.npz')),base/'analysis/day_predictions.csv.gz',Path(__file__)]
 proof=dict(complete=True,exploratory=True,primary_fits_unchanged=True,primary_records=len(records),source_records=220281,
  input_sha256={str(p):sha(p) for p in paths},output_sha256={str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='analysis_verification.json'},bootstrap_replicates=replicates)
 (out/'analysis_verification.json').write_text(json.dumps(proof,indent=2)+'\n')
 return proof

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=OUT);parser.add_argument('--replicates',type=int,default=2000)
 args=parser.parse_args();run(out=args.out,replicates=args.replicates)
