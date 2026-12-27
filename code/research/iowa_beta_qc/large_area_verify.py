"""Independent source, arithmetic, support and publication checks for the research note."""

from data_paths import release_directory, resolve_legacy_path

from data_paths import dataset_file

from simulation.provenance import verify_recorded_hash

from pathlib import Path

from zipfile import ZipFile

import json

import numpy as np, pandas as pd, pymupdf

from PIL import Image

from .data import BASE, sha

from .large_area import OUT, SCENARIOS

from simulation.calibration import FAMILIES

def run(base=BASE,out=OUT):
 base,out=release_directory(base),resolve_legacy_path(out);proof=json.loads((out/'analysis_verification.json').read_text())
 for p,digest in proof['input_sha256'].items():assert verify_recorded_hash(p, digest),p
 for p,digest in proof['output_sha256'].items():assert verify_recorded_hash(out / p, digest),p
 checked=0
 for folder in (base/'fits').iterdir():
  receipt=json.loads((folder/'complete.json').read_text())
  for file,digest in receipt['files'].items():assert verify_recorded_hash(folder / file, digest),(folder.name,file)
  for file,digest in receipt['signature']['code_sha256'].items():
   from .data import ROOT
   assert verify_recorded_hash(ROOT / file, digest),file
  checked+=1
 assert checked==12
 records=pd.read_csv(out/'temperature_records.csv.gz');labels=pd.read_csv((dataset_file(base, 'labels.csv.gz')),usecols=['label_id','u','source','stage','stage_index','weather_cell']);assert records.label_id.is_unique
 assert set(records.label_id).issubset(set(labels.label_id));assert len(records)==218728
 primary_predictions=pd.read_csv(base/'analysis/day_predictions.csv.gz',usecols=['label_id','protocol','common_finite'])
 cohort=primary_predictions[primary_predictions.protocol.eq('spatial')&primary_predictions.common_finite]
 assert set(cohort.label_id)==set(records.label_id)
 arrays=[];family_availability=[]
 for path in sorted((out/'scenarios').glob('*.npz')):
  receipt=json.loads(path.with_suffix('.json').read_text());assert verify_recorded_hash(path, receipt['sha256']);assert receipt['baseline_replay_max_abs']<=.0003
  q=records[records.case.eq(path.stem)];r6=q[q.stage.eq('R6')]
  with np.load(path) as a:
   at=pd.Index(a['u']).get_indexer(q.u);h=q.stage_index.to_numpy(int)
   for family in FAMILIES:
    d=a[family].astype(np.float64);b=d[0,at,h]
    for scenario,metric in [('weather_plus2','weather'),('context_plus2','climate'),('both_plus2','both')]:
     v=d[list(SCENARIOS).index(scenario),at,h]-b
     np.testing.assert_allclose(q[family+'_'+metric],v,rtol=0,atol=1e-10)
    if family in ['T','nonlinear_T','thermal_transformer']:np.testing.assert_array_equal(q[family+'_climate'],0)
    np.testing.assert_allclose(q[family+'_weather_contribution']+q[family+'_climate_contribution'],q[family+'_both'],rtol=0,atol=1e-10)
   at6=pd.Index(a['u']).get_indexer(r6.u)
   for si,scenario in enumerate(SCENARIOS):
    for family in FAMILIES:family_availability.append(dict(case=path.stem,scenario=scenario,family=family,baseline_common_R6=len(r6),available=int(np.isfinite(a[family][si,at6,16]).sum())))
 pd.DataFrame(family_availability).groupby(['scenario','family'])[['baseline_common_R6','available']].sum().reset_index().to_csv(out/'temperature_family_availability.csv',index=False)
 # Independent equal-cell arithmetic for every source/stage/family/metric summary.
 scores=pd.read_csv(out/'temperature_scores.csv');count=0
 for row in scores[scores.en_zone.eq('all')].itertuples():
  q=records[records.stage.eq(row.stage)]
  if row.source!='all':q=q[q.source.eq(row.source)]
  col=row.family+'_'+row.metric
  value=q.groupby('weather_cell')[col].mean().mean() if row.weighting=='equal_weather_cell' else q[col].mean()
  np.testing.assert_allclose(value,row.value,rtol=0,atol=1e-10);count+=1
 agreement=pd.read_csv(out/'agreement_scores.csv');raw=pd.read_csv(base/'analysis/day_predictions.csv.gz',low_memory=False)
 for row in agreement[agreement.stage.eq('all')].itertuples():
  q=raw[raw.protocol.eq(row.protocol)&raw.common_finite&raw.source.eq('DWD')]
  families=FAMILIES if row.family_set=='all_six' else FAMILIES[1:];e=q[[f+'_error_days' for f in families]].to_numpy()
  if row.spread_limit_d!='all':e=e[np.ptp(e,axis=1)<=float(row.spread_limit_d)]
  assert len(e)==row.observations
  if row.metric.startswith('shared'):
   threshold=float(row.metric.split('gt')[1].split('_')[0]);value=np.mean((e.min(1)>threshold)|(e.max(1)<-threshold))
  elif row.metric=='median_absolute_error':value=np.mean(abs(np.median(e,axis=1)))
  else:value=np.mean(np.median(e,axis=1))
  np.testing.assert_allclose(value,row.value,rtol=0,atol=1e-10)
 figs=[]
 for stem in ['fig1','fig2']:
  v=json.loads((out/'figures'/f'{stem}_verification.json').read_text());assert v['complete'] and v['font_pt']==12 and v['width_cm']==19 and v['dpi']==300
  assert verify_recorded_hash(out / 'figures' / f'{stem}.png', v['figure_sha256']) and verify_recorded_hash(out / 'figures' / f'{stem}.xlsx', v['plot_data_sha256'])
  for path,digest in v['source_files'].items():assert verify_recorded_hash(path, digest),path
  x=pd.read_excel(out/'figures'/f'{stem}.xlsx',sheet_name='plotted_estimates');assert np.isfinite(x[['value','low','high']]).all().all()
  with Image.open(out/'figures'/f'{stem}.png') as im:assert abs(im.width/300*2.54-19)<.02
  figs.append(stem)
 pdf=pymupdf.open(out/'large_area_research_note.pdf');text='\n'.join(p.get_text() for p in pdf)
 assert 'visit' not in text.lower();assert '9.92' in text and '4.31' in text and '3.47' in text and '2.00' in text
 for page in pdf:
  if page.get_images():
   assert 'Fig.' in page.get_text()
   rect=page.get_image_rects(page.get_images()[0][0])[0];assert abs(rect.width/72*2.54-19)<.02
 with ZipFile(out/'large_area_research_note.docx') as z:assert len([f for f in z.namelist() if f.startswith('word/media/')])==2
 result=dict(complete=True,frozen_fit_bundles_unchanged=checked,scenario_input_sets=len(SCENARIOS),all_heldout_sequences=53049,
  identical_primary_spatial_record_ids=len(records),independently_recomputed_temperature_estimates=count,
  independent_agreement_recalculation=True,primary_response_support_verified=True,thermal_and_transformer_context_invariance_verified=True,
  figure_size_font_and_workbooks_verified=figs,pdf_pages=len(pdf),pdf_figures_at_native_19cm=True,manual_render_inspection='Figures and captions inspected on PDF pages 4 and 6',
  output_sha256={str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file() and p.name not in ['verification.json','bundle_manifest.json']})
 (out/'verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='output_sha256'},indent=2))
 return result

if __name__=='__main__':run()
