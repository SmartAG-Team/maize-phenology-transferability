"""Two-model future consequences on independently reconstructed common support."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from simulation.runner import dump
from .two_model_config import ROOT,TRIAL,CLIMATE,FAMILIES,ZONES
from .verification import sha


def summarize(x,sites,*,gcms):
    x=np.asarray(x,float)
    if x.ndim!=6 or x.shape[1]!=3 or x.shape[3:]!=(len(sites),2,3):raise ValueError('Wrong climate exposure axes')
    complete=np.isfinite(x).all(axis=(0,1,2,5));common=complete.all(1)
    if not common.any():raise ValueError('No complete two-model climate locations')
    coverage=sites.copy();coverage['used_pair']=common
    for i,f in enumerate(FAMILIES):coverage[f+'_complete']=complete[:,i]
    means=x.mean(2);rows=[];supports=[]
    masks=[('all',np.ones(len(sites),bool)),*[(z,sites.en_zone.eq(z).to_numpy()) for z in ZONES if sites.en_zone.eq(z).any()]]
    for zone,mask in masks:
        use=common&mask
        supports.append(dict(en_zone=zone,available_sites=int(mask.sum()),common_sites=int(use.sum())))
        if not use.any():continue
        for si,scenario in enumerate(['ssp245','ssp585']):
            for ti,threshold in enumerate([25,30,35]):
                for gi,gcm in enumerate(gcms):
                    for fi,f in enumerate(FAMILIES):
                        a=float(means[gi,0,use,fi,ti].mean());b=float(means[gi,si+1,use,fi,ti].mean())
                        rows.append(dict(en_zone=zone,scenario=scenario,threshold_c=threshold,gcm=gcm,family=f,
                            sites=int(use.sum()),baseline_exposure_d=a,future_exposure_d=b,change_d=b-a))
    gcm=pd.DataFrame(rows)
    agg={'sites':('sites','first')}
    for field in ['baseline_exposure_d','future_exposure_d','change_d']:
        prefix=field.removesuffix('_d')
        agg[field]=(field,'mean');agg[prefix+'_gcm_min_d']=(field,'min');agg[prefix+'_gcm_max_d']=(field,'max')
    ensemble=gcm.groupby(['scenario','threshold_c','en_zone','family'],sort=False).agg(**agg).reset_index()
    effect=[]
    for (s,t,z),q in ensemble.groupby(['scenario','threshold_c','en_zone'],sort=False):
        q=q.set_index('family');a,b=q.loc['T'],q.loc['linear_MLP']
        effect.append(dict(scenario=s,threshold_c=t,en_zone=z,sites=int(a.sites),
            baseline_difference_d=b.baseline_exposure_d-a.baseline_exposure_d,
            future_difference_d=b.future_exposure_d-a.future_exposure_d,
            change_difference_d=b.change_d-a.change_d,
            future_relative_difference_percent=100*(b.future_exposure_d/a.future_exposure_d-1) if a.future_exposure_d>0 else np.nan))
    return dict(site_support=coverage,regional_support=pd.DataFrame(supports),regional_gcm_responses=gcm,
        regional_ensemble_responses=ensemble,correction_effects=pd.DataFrame(effect))


def prepare(*,force=False):
    CLIMATE.mkdir(parents=True,exist_ok=True)
    source=TRIAL/'climate/heat_exposure_arrays.npz'
    site_path=ROOT/'data/simulation_results/iowa_ssp_20261030/sites.csv'
    input_files=[source,site_path,TRIAL/'climate/verification.json',Path(__file__),Path(__file__).with_name('two_model_config.py')]
    hashes={str(p):sha(p) for p in input_files};proof_path=CLIMATE/'verification.json'
    if proof_path.exists() and not force:
        proof=json.loads(proof_path.read_text())
        if proof.get('source_sha256')==hashes and all((CLIMATE/p).exists() and sha(CLIMATE/p)==h for p,h in proof['output_sha256'].items()):
            return {k:pd.read_csv(CLIMATE/v) for k,v in proof['tables'].items()}
    original=json.loads((TRIAL/'climate/verification.json').read_text())
    assert sha(source)==original['output_sha256']['heat_exposure_arrays.npz']
    sites=pd.read_csv(site_path)
    with np.load(source,allow_pickle=False) as z:
        families=list(z['families']);indices=[families.index(f) for f in FAMILIES]
        np.testing.assert_array_equal(z['weather_cell'],sites.weather_cell.to_numpy(str))
        x=np.take(z['exposure_d'],indices,axis=4)
        metadata={name:z[name].copy() for name in ['gcms','periods','thresholds_c','weather_cell']}
    tables=summarize(x,sites,gcms=list(metadata['gcms']))
    assert int(tables['site_support'].used_pair.sum())==4030
    for name,table in tables.items():table.to_csv(CLIMATE/(name+'.csv'),index=False)
    # Replay selected source-model means on the now independently verified pair cohort.
    previous=pd.read_csv(TRIAL/'climate/regional_ensemble_responses.csv')
    check=tables['regional_ensemble_responses'].merge(previous,on=['scenario','threshold_c','en_zone','family'],suffixes=('','_source'))
    assert len(check)==len(tables['regional_ensemble_responses'])
    for c in ['baseline_exposure_d','future_exposure_d','change_d']:
        np.testing.assert_allclose(check[c],check[c+'_source'],atol=1e-12,rtol=0)
    np.savez_compressed(CLIMATE/'heat_exposure_arrays.npz',exposure_d=x,families=np.array(FAMILIES),**metadata)
    summary=dict(complete=True,families=list(FAMILIES),all_sites=len(sites),complete_sites=4030,
        gcms=list(metadata['gcms']),periods=list(metadata['periods']),thresholds_c=list(metadata['thresholds_c']),
        source_replay_max_abs_d=float(max(abs(check[c]-check[c+'_source']).max() for c in ['baseline_exposure_d','future_exposure_d','change_d'])),
        conditions='Original fixed sowing, fitted parameters and historical reference-climate predictors',
        inference='Consequences of phenology correction; future accuracy not established',
        weighting='Equal evaluated locations within region and equal GCMs; no crop-area weighting')
    dump(CLIMATE/'summary.json',summary)
    files=[*(name+'.csv' for name in tables),'heat_exposure_arrays.npz','summary.json']
    proof=dict(complete=True,source_sha256=hashes,output_sha256={n:sha(CLIMATE/n) for n in files},tables={k:k+'.csv' for k in tables})
    dump(proof_path,proof)
    return tables


if __name__=='__main__':
    prepare();print((CLIMATE/'summary.json').read_text())
