"""Support, phenological-window and seasonal-boundary checks for input sensitivities."""

from data_paths import release_directory, resolve_legacy_path

from data_paths import dataset_file

from pathlib import Path

import json

import numpy as np, pandas as pd

from scipy.spatial import Delaunay

from .data import BASE, sha

from simulation.calibration import FAMILIES

from .day_metrics import clustered_estimates

from .large_area import OUT, SCENARIOS, PRIMARY, symmetric_response

def run(base=BASE,out=OUT,replicates=2000):
 base,out=release_directory(base),resolve_legacy_path(out);units=pd.read_csv((dataset_file(base, 'units.csv.gz')),low_memory=False).set_index('u')
 records=pd.read_csv(out/'temperature_records.csv.gz');support=[];windows=[];avail=[]
 for path in sorted((out/'scenarios').glob('*.npz')):
  case=path.stem;mem=pd.read_csv(base/'fits'/case/'memberships.csv.gz');source=units.loc[mem[mem.role.isin(['training','validation'])].u].drop_duplicates('weather_cell')
  climate=source[['mat_c','dtr_c']].to_numpy();center=climate.mean(0);scale=climate.std(0);hull=Delaunay((climate-center)/scale)
  target=units.loc[mem[mem.role.eq('test')].u];x=target[['mat_c','dtr_c']].to_numpy();shift=x.copy();shift[:,0]+=2
  s=target[['unit','weather_cell','source','en_zone','year','sowing_date']].reset_index();s['case']=case
  s['baseline_in_climate_hull']=hull.find_simplex((x-center)/scale)>=0;s['shifted_in_climate_hull']=hull.find_simplex((shift-center)/scale)>=0
  support.append(s)
  with np.load(path) as a:
   labels=records[records.case.eq(case)&records.stage.eq('R6')].copy();at=pd.Index(a['u']).get_indexer(labels.u);assert (at>=0).all()
   days=pd.to_datetime(labels.u.map(units.sowing_date));end_of_year=pd.to_datetime((days.dt.year+1).astype(str)+'-01-01');remaining=(end_of_year-days).dt.days.to_numpy()
   pi=[list(SCENARIOS).index(n) for n in PRIMARY]
   values=np.stack([a[f][pi][:,at][:,:,[0,10,16]] for f in FAMILIES],axis=-1).astype(np.float64)
  finite=np.isfinite(values).all(axis=(0,2,3));assert finite.all()
  sameyear=(values[0,:,-1,:]<remaining[:,None]).all(1)
  labels['all_R6_before_year_end']=sameyear
  for fi,f in enumerate(FAMILIES):
   for window,lo,hi in [('VE_to_VT',0,1),('VT_to_R6',1,2),('VE_to_R6',0,2)]:
    durations=values[:,:,hi,fi]-values[:,:,lo,fi];parts=symmetric_response(*durations)
    q=labels[['label_id','u','weather_cell','source','en_zone','case','all_R6_before_year_end']].copy();q['family']=f;q['window']=window
    for j,m in enumerate(['weather','climate','both','weather_contribution','climate_contribution']):q[m]=parts[:,j]
    windows.append(q)
  avail.append(labels[['label_id','all_R6_before_year_end']])
 sup=pd.concat(support,ignore_index=True);win=pd.concat(windows,ignore_index=True);year=pd.concat(avail)
 sup.to_csv(out/'context_support.csv',index=False);win.to_csv(out/'window_response_records.csv.gz',index=False,compression={'method':'gzip','mtime':0})
 records=records.merge(sup[['u','baseline_in_climate_hull','shifted_in_climate_hull']],on='u',validate='many_to_one').merge(year,on='label_id',how='left',validate='one_to_one')
 rows=[];metrics=['weather','climate','both','weather_contribution','climate_contribution'];cols=[f+'_'+m for f in FAMILIES for m in metrics]
 strata={'both_climate_contexts_supported':records.baseline_in_climate_hull&records.shifted_in_climate_hull,'same_year_R6':records.all_R6_before_year_end.eq(True)}
 for restriction,mask in strata.items():
  for stage,g in records[mask].groupby('stage'):
   cells=g.groupby('weather_cell')[cols].mean().reset_index();est=clustered_estimates(cells,cells[cols].to_numpy(),replicates)
   for c,e in zip(cols,est):
    f,m=next((f,m) for f in FAMILIES for m in metrics if c==f+'_'+m)
    rows.append(dict(restriction=restriction,stage=stage,family=f,metric=m,records=len(g),**e))
 pd.DataFrame(rows).to_csv(out/'temperature_support_sensitivity.csv',index=False)
 rows=[];cell_rows=[]
 for restriction,frame in [('all',win),('same_year_R6',win[win.all_R6_before_year_end])]:
  for (family,window),g in frame.groupby(['family','window']):
   cells=g.groupby('weather_cell')[metrics].mean().reset_index();cells['family']=family;cells['window']=window;cells['restriction']=restriction;cell_rows.append(cells)
   estimates=clustered_estimates(cells,cells[metrics].to_numpy(),replicates)
   for m,e in zip(metrics,estimates):rows.append(dict(restriction=restriction,window=window,family=family,metric=m,records=len(g),**e))
 pd.DataFrame(rows).to_csv(out/'window_response_scores.csv',index=False);pd.concat(cell_rows).to_csv(out/'window_response_cells.csv.gz',index=False,compression={'method':'gzip','mtime':0})
 # Scenario-specific nonlinear responses and availability on the original baseline-valid observed cohorts.
 labels=pd.read_csv((dataset_file(base, 'labels.csv.gz')),usecols=['label_id','u','source','stage_index','stage','weather_cell'])
 rows=[];availability=[]
 for path in sorted((out/'scenarios').glob('*.npz')):
  with np.load(path) as a:
   q=labels[labels.u.isin(a['u'])];at=pd.Index(a['u']).get_indexer(q.u);h=q.stage_index.to_numpy(int)
   arrays=np.stack([a[f][:,at,h] for f in FAMILIES],axis=-1).astype(np.float64);bfinite=np.isfinite(arrays[0]).all(1)
   for si,scenario in enumerate(SCENARIOS):
    finite=np.isfinite(arrays[si]).all(1)&bfinite
    part=q.loc[finite,['label_id','weather_cell','stage']].copy();part['scenario']=scenario
    for fi,f in enumerate(FAMILIES):part[f]=arrays[si,finite,fi]-arrays[0,finite,fi]
    rows.append(part)
 changes=pd.concat(rows);summary=[]
 for (scenario,stage),q in changes.groupby(['scenario','stage']):
  cells=q.groupby('weather_cell')[list(FAMILIES)].mean().reset_index();est=clustered_estimates(cells,cells[list(FAMILIES)].to_numpy(),replicates)
  for f,e in zip(FAMILIES,est):summary.append(dict(scenario=scenario,stage=stage,family=f,records=len(q),**e))
 pd.DataFrame(summary).to_csv(out/'all_scenario_scores.csv',index=False)
 # Paired change between the two warming input policies, retaining its covariance.
 rows=[]
 for (stage,source),q in records.groupby(['stage','source']):
  for family in FAMILIES:
   g=q[['weather_cell']].copy();g['difference']=q[family+'_both']-q[family+'_weather'];cells=g.groupby('weather_cell').difference.mean().reset_index()
   e=clustered_estimates(cells,cells.difference.to_numpy(),replicates)[0];rows.append(dict(stage=stage,source=source,family=family,**e))
 for stage,q in records.groupby('stage'):
  for family in FAMILIES:
   g=q[['weather_cell']].copy();g['difference']=q[family+'_both']-q[family+'_weather'];cells=g.groupby('weather_cell').difference.mean().reset_index()
   e=clustered_estimates(cells,cells.difference.to_numpy(),replicates)[0];rows.append(dict(stage=stage,source='all',family=family,**e))
 pd.DataFrame(rows).to_csv(out/'warming_policy_contrasts.csv',index=False)
 proof=dict(complete=True,exploratory=True,scenario_inputs_reused=True,script_sha256=sha(__file__),
  climate_hull='Convex hull of distinct final-source weather-cell MAT/DTR, computed separately per spatial fold; a range check, not proof of dense local support.',
  seasonal_check='All five baseline R6 predictions before 1 January after the recorded sowing year; sensitivity subset only.',
  phase_support='Identical common-finite R6-observed planting sequences; VE, VT and R6 are simulated endpoints; no counterfactual duration accuracy claim.',
  primary_records=len(records),climate_hull_supported_records=int((records.baseline_in_climate_hull&records.shifted_in_climate_hull).sum()),
  R6_records=int(records.stage.eq('R6').sum()),same_year_R6_records=int(records.all_R6_before_year_end.eq(True).sum()),
  input_sha256={str(p):sha(p) for p in [(dataset_file(base, 'units.csv.gz')),(dataset_file(base, 'labels.csv.gz')),out/'temperature_records.csv.gz']})
 (out/'sensitivity_verification.json').write_text(json.dumps(proof,indent=2)+'\n');print(json.dumps(proof),flush=True)

if __name__=='__main__':run()
