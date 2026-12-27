"""Apply new spatial linear-correction fits to the preserved daily climate forcing."""
from __future__ import annotations
import argparse,json,pickle
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from model.prediction import _predict_artifact
from model.common.schema import STAGES
from simulation.common.climate import _inputs,GCMS,HISTORICAL,FUTURE
from simulation.runner import dump
from .linear_mlp_trial import OUT,ROOT
from .linear_mlp_evaluation import FAMILIES,EVIDENCE,NAMES
from .climate import fractional_heat,factorial_components
from .verification import sha

PERIODS=('historical','ssp245','ssp585');THRESHOLDS=(25.,30.,35.)
SOURCE=EVIDENCE/'three_model_revision/climate'


def apply_models(sites,raw,context,models):
    result=np.full((len(sites),len(STAGES)),np.nan,np.float32)
    if not set(sites.case)<=set(models):raise ValueError('Missing saved spatial correction')
    units=sites.copy();units['u']=np.arange(len(sites));lengths=np.full(len(sites),raw.shape[1])
    for case,artifact in models.items():
        ids=np.flatnonzero(sites.case.eq(case))
        if len(ids):result[ids]=_predict_artifact(artifact,raw,lengths,context,units,ids)
    return result


def summarize_climate(x,sites,*,gcms=GCMS):
    x=np.asarray(x,float)
    if x.ndim!=6 or x.shape[1]!=3 or x.shape[3:]!=(len(sites),4,3):
        raise ValueError('Expected GCM/period/year/site/four-model/threshold heat axes')
    support=np.isfinite(x).all(axis=(0,1,2,5));common=support.all(1)
    if not common.any():raise ValueError('No common finite four-model climate locations')
    coverage=sites.copy();coverage['used_all_four']=common
    for i,f in enumerate(FAMILIES):coverage[f+'_complete']=support[:,i]
    means=x.mean(axis=2);rows=[];parts=[]
    masks=[('all',np.ones(len(sites),bool)),*[(z,sites.en_zone.eq(z).to_numpy()) for z in sorted(sites.en_zone.unique())]]
    for si,scenario in enumerate(PERIODS[1:]):
        for zone,mask in masks:
            use=common&mask
            if not use.any():continue
            for ti,threshold in enumerate(THRESHOLDS):
                matrices=[]
                for gi,gcm in enumerate(gcms):
                    for fi,f in enumerate(FAMILIES):
                        baseline=float(means[gi,0,use,fi,ti].mean());future=float(means[gi,si+1,use,fi,ti].mean())
                        rows.append(dict(scenario=scenario,en_zone=zone,threshold_c=threshold,gcm=gcm,
                            family=f,sites=int(use.sum()),baseline_exposure_d=baseline,
                            future_exposure_d=future,change_d=future-baseline))
                q=pd.DataFrame(rows[-len(gcms)*4:])
                matrix=q.pivot(index='gcm',columns='family',values='change_d').loc[list(gcms),list(FAMILIES)].to_numpy()
                for role,indices in [('four_models',[0,1,2,3]),('without_uncorrected_linear',[1,2,3])]:
                    a=matrix[:,indices];part=factorial_components(a)
                    parts.append(dict(scenario=scenario,en_zone=zone,threshold_c=threshold,role=role,
                        sites=int(use.sum()),models=len(indices),gcms=len(gcms),
                        ensemble_sd_d=float(np.sqrt(part['total_ss']/a.size)),**part))
    gcm=pd.DataFrame(rows)
    ensemble=gcm.groupby(['scenario','en_zone','threshold_c','family'],sort=False).agg(
        sites=('sites','first'),baseline_exposure_d=('baseline_exposure_d','mean'),
        future_exposure_d=('future_exposure_d','mean'),change_d=('change_d','mean'),
        change_gcm_min_d=('change_d','min'),change_gcm_max_d=('change_d','max')).reset_index()
    return dict(site_support=coverage,regional_gcm_responses=gcm,regional_ensemble_responses=ensemble,
        factorial_components=pd.DataFrame(parts))


def climate_signature(weights,sites_path,source_array,forcing_paths):
    from simulation.common.weather_store import verify_store
    code=[Path(__file__),Path(__file__).with_name('climate.py'),ROOT/'code/observations/daylength.py']
    code.extend(p for folder in ['model','simulation/common'] for p in (ROOT/folder).rglob('*.py'))
    forcing={}
    for path in forcing_paths:
        path=Path(path);verify_store(path);forcing[str(path)]=sha(path)
    return dict(models=weights,code={str(p):sha(p) for p in sorted(set(code))},forcing=forcing,
        sites_sha256=sha(sites_path),original_heat_sha256=sha(source_array),
        families=list(FAMILIES),stage_order=list(STAGES),periods=list(PERIODS),thresholds=list(THRESHOLDS),
        gcms=list(GCMS),historical_years=list(HISTORICAL),future_years=list(FUTURE))


def verify_cached_season(target,signature):
    target=Path(target);receipt=target.with_suffix('.json')
    if not target.exists() or not receipt.exists():return False
    info=json.loads(receipt.read_text())
    if info['signature']!=signature:raise ValueError('Changed climate trial signature; use a new directory')
    if sha(target)!=info['sha256']:raise ValueError('Corrupt climate trial season')
    return True


def run(out=OUT):
    torch.set_num_threads(2);out=Path(out);folder=out/'climate';annual=folder/'annual';annual.mkdir(parents=True,exist_ok=True)
    sites=pd.read_csv(ROOT/'data/simulation_results/iowa_ssp_20261030/sites.csv')
    models={};weights={}
    for case in sites.case.unique():
        p=out/'fits'/case/'bundle.pkl'
        record=json.loads((p.parent/'complete.json').read_text())
        if sha(p)!=record['files']['bundle.pkl']:raise ValueError('Changed spatial fit')
        with p.open('rb') as stream:models[case]=pickle.load(stream)['model']
        weights[str(p)]=sha(p)
    source_array=SOURCE/'heat_exposure_arrays.npz'
    with np.load(source_array,allow_pickle=False) as z:
        np.testing.assert_array_equal(z['weather_cell'],sites.weather_cell.to_numpy(str))
        np.testing.assert_array_equal(z['families'],np.array(['T','nonlinear_T','residual_MLP']))
        np.testing.assert_array_equal(z['gcms'],np.array(GCMS))
        np.testing.assert_array_equal(z['periods'],np.array(PERIODS))
        np.testing.assert_array_equal(z['thresholds_c'],np.array(THRESHOLDS))
        original=z['exposure_d'];x=np.full((*original.shape[:4],4,3),np.nan,np.float32)
        x[:,:,:,:,[0,2,3],:]=original
    from simulation.common.weather_store import store_path
    signature=climate_signature(weights,ROOT/'data/simulation_results/iowa_ssp_20261030/sites.csv',
        source_array,[store_path('baseline'),store_path('ssp')])
    code_files=[Path(name) for name in signature['code']]
    forcing_hashes={};outputs=[]
    for gi,gcm in enumerate(GCMS):
        for pi,period in enumerate(PERIODS):
            for yi,year in enumerate(HISTORICAL if pi==0 else FUTURE):
                target=annual/f'{gcm}_{period}_{year}.npz';receipt=target.with_suffix('.json')
                reusable=verify_cached_season(target,signature)
                if reusable:
                    with np.load(target) as z:heat=z['heat_d']
                else:
                    raw,context,valid,hashes=_inputs(gcm,period,year,sites,ROOT/'data/weather')
                    if not valid.all():raise ValueError('Incomplete daily climate forcing')
                    pred=apply_models(sites,raw,context,models)
                    heat=fractional_heat(raw[:,:,1],pred[:,STAGES.index('R1')],pred[:,STAGES.index('R3')]).astype(np.float32)
                    np.savez_compressed(target,heat_d=heat,stage_dates=pred,
                        weather_cell=sites.weather_cell.to_numpy(str),stage_order=np.array(STAGES))
                    dump(receipt,dict(complete=True,signature=signature,sha256=sha(target),climate_sha256=hashes))
                x[gi,pi,yi,:,1,:]=heat;outputs.extend([target,receipt])
            print(f'Linear+MLP climate complete: {gcm} {period}',flush=True)
    tables=summarize_climate(x,sites)
    for name,table in tables.items():table.to_csv(folder/(name+'.csv'),index=False)
    array=folder/'heat_exposure_arrays.npz'
    np.savez_compressed(array,exposure_d=x,weather_cell=sites.weather_cell.to_numpy(str),families=np.array(FAMILIES),
        gcms=np.array(GCMS),periods=np.array(PERIODS),thresholds_c=np.array(THRESHOLDS))
    # Existing selected-model exposures must be bit-for-bit unchanged, including missing values.
    np.testing.assert_array_equal(x[:,:,:,:,[0,2,3],:],original)
    summary=dict(complete=True,families=list(FAMILIES),common_locations=int(tables['site_support'].used_all_four.sum()),
        original_three_complete_locations=4030,original_selected_model_heat_arrays_unchanged=True,
        years_per_period=20,gcms=list(GCMS),periods=list(PERIODS),thresholds_c=list(THRESHOLDS),
        management='Original fixed sowing, fitted parameters and historical reference-climate predictors',
        support='Identical finite four-model cohort across GCMs, periods, years and thresholds',
        all_region_means=json.loads(tables['regional_ensemble_responses'].query("en_zone=='all' and threshold_c==30").to_json(orient='records')))
    dump(folder/'summary.json',summary)
    current=[array,folder/'summary.json',*[folder/(name+'.csv') for name in tables]]
    dump(folder/'verification.json',dict(complete=True,source_sha256={**weights,
        **signature['code'],**signature['forcing'],str(source_array):sha(source_array),
        str(ROOT/'data/simulation_results/iowa_ssp_20261030/sites.csv'):signature['sites_sha256']},
        output_sha256={str(p.relative_to(folder)):sha(p) for p in [*current,*outputs]},
        original_selected_arrays_bitwise_equal=True))
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=OUT);args=p.parse_args()
    print(json.dumps(run(args.out),indent=2))
