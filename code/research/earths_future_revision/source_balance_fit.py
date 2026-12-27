"""Restartable, source-weighted calibration with identical recorded-date targets."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from data_paths import dataset_file
from model.common.schema import FAMILIES, STAGES
from model.prediction import predict_bundle
from simulation.common.data import ROOT, BASE, load_dataset
from simulation.common.observations import _admit, _weights
from simulation.runner import design, split, dump
from simulation.calibration import fit_bundle

DEST = ROOT/'data/simulation_results/earths_future_revision_20261101/source_balance'
MASSES = (.25, .5, .75)
CASES = [c for c in design() if c.protocol in ('spatial', 'temporal')]


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def date_targets(labels, units, dwd_mass):
    if not 0 < dwd_mass < 1:
        raise ValueError('Both sources require a positive source mass')
    required = ['u','source','stage_index','elapsed_days','label_id']
    d = labels[required].copy().rename(columns={'stage_index':'head','elapsed_days':'observed'})
    if not d.source.isin(['DWD','C2D2']).all() or not d.label_id.is_unique:
        raise ValueError('Unique source-labelled recorded dates required')
    d = d.merge(units[['u','site','site_year']],on='u',how='left',validate='many_to_one')
    if d.site.isna().any() or not np.isfinite(d.observed).all():
        raise ValueError('Missing source identity or recorded day')
    d['_source_mass'] = np.where(d.source.eq('DWD'),dwd_mass,1-dwd_mass)
    return d


def fit_one(case_name, mass):
    case = next(c for c in CASES if c.name == case_name)
    folder = DEST/'fits'/f'dwd_{mass:g}'/case.name
    folder.mkdir(parents=True,exist_ok=True)
    complete = folder/'complete.json'
    protocol = json.loads((DEST/'protocol_before_fit.json').read_text())
    # Always verify data, including when resuming an already completed fit.
    data=load_dataset()
    dependencies=dict(
        source_sha256={str(p.relative_to(ROOT)):sha(p) for top in ['model','simulation']
            for p in sorted((ROOT/top).rglob('*.py')) if '__pycache__' not in p.parts},
        input_manifest_sha256=sha(dataset_file(BASE,'manifest.json')),
        input_table_sha256={name:sha(dataset_file(BASE,name+'.csv.gz')) for name in ['units','labels','dates','visits']})
    signature = dict(case=case.name,dwd_mass=mass,max_updates=320,
        protocol_sha256=sha(DEST/'protocol_before_fit.json'),
        fit_source_sha256=sha(__file__),observation_weights_sha256=sha(ROOT/'simulation/common/observations.py'),
        dependency_fingerprint_sha256=hashlib.sha256(json.dumps(dependencies,sort_keys=True).encode()).hexdigest())
    if complete.exists():
        record=json.loads(complete.read_text())
        if record['signature']!=signature:
            raise ValueError('Existing sensitivity fit has a different signature')
        for name,digest in record['files'].items():
            if sha(folder/name)!=digest:raise ValueError('Changed sensitivity artifact: '+name)
        print('Verified '+str(folder),flush=True)
        return
    print(f'Starting {case.name}, DWD mass={mass:g}',flush=True)
    dump(folder/'dependencies.json',dependencies)
    dates=date_targets(data.labels,data.units,mass)
    visits=data.visits.iloc[:0].copy()
    train,tune,target,excluded=split(data.units,case)
    lengths=data.lengths.copy()
    if case.protocol=='temporal':
        prefix=(pd.Timestamp(f'{case.cutoff}-01-01')-pd.to_datetime(data.units.sowing_date)).dt.days.to_numpy()
        source=np.r_[train,tune]
        lengths[source]=np.minimum(lengths[source],np.maximum(prefix[source],0))
    source=np.union1d(train,tune)
    admitted={}
    for role,ids in [('training',train),('validation',tune),('final',source)]:
        d,_=_admit(dates,visits,ids,lengths,data.units)
        w=_weights(d)
        admitted[role]=dict(records=len(d),sources={s:dict(records=int(d.source.eq(s).sum()),
            total_weight=float(w[d.source.eq(s)].sum())) for s in ['DWD','C2D2']})
        for s,expected in [('DWD',mass),('C2D2',1-mass)]:
            if not np.isclose(admitted[role]['sources'][s]['total_weight'],expected):
                raise ValueError('Source mass not preserved in '+role)
    bundle=fit_bundle(data.raw,lengths,data.context,data.units,dates,visits,train,tune,
        joint_weight=0.,seed=17+case.fold,steps=320)
    receipt=bundle['receipts']
    for name in ['final_source_units','normalization_units']:
        assert set(receipt[name])<=set(source) and not set(receipt[name])&set(target)
    for phase,teachers in receipt['teacher_memberships'].items():
        for row in teachers:
            for name in ['fit_units','held_units','selection_fit_units','selection_tune_units']:
                assert set(row.get(name,[]))<=set(source)
                assert not set(row.get(name,[]))&set(target)
            assert not set(row.get('fit_units',[]))&set(row.get('held_units',[]))
            assert not set(row.get('selection_fit_units',[]))&set(row.get('selection_tune_units',[]))
    pred=predict_bundle(bundle,data.raw,data.lengths,data.context,data.units,target)
    with (folder/'bundle.pkl').open('wb') as f:pickle.dump(bundle,f,protocol=pickle.HIGHEST_PROTOCOL)
    np.savez_compressed(folder/'stage_schedules.npz',u=target,stage_order=np.asarray(STAGES),**pred)
    q=data.labels[data.labels.u.isin(target)].copy()
    index=pd.Index(target).get_indexer(q.u)
    export=q[['label_id','u','unit','source','weather_cell','year','en_zone','stage','stage_index','elapsed_days']].copy()
    for family in FAMILIES:
        export[family+'_error_days']=pred[family][index,q.stage_index.to_numpy(int)]-q.elapsed_days.to_numpy(float)
    export.to_csv(folder/'predictions.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    membership=pd.concat([data.units.iloc[ids].assign(role=role) for role,ids in
        [('training',train),('validation',tune),('test',target),('excluded',excluded)]])
    membership.to_csv(folder/'memberships.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    dump(folder/'fit_receipt.json',dict(source_masses=admitted,uniform_recorded_date_targets=True,
        original_targets_modified=False,test_excluded=True,temporal_weather_prefixes=case.protocol=='temporal',
        fitting=receipt,source_label_sha256=sha(dataset_file(BASE,'labels.csv.gz'))))
    files=['bundle.pkl','stage_schedules.npz','predictions.csv.gz','memberships.csv.gz','fit_receipt.json','dependencies.json']
    dump(complete,dict(complete=True,signature=signature,files={n:sha(folder/n) for n in files}))
    print(f'Completed {case.name}, DWD mass={mass:g}; seconds={receipt["timings_seconds"]:.1f}',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case');parser.add_argument('--mass',type=float)
    parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    DEST.mkdir(parents=True,exist_ok=True)
    protocol_path=DEST/'protocol_before_fit.json'
    protocol=dict(version='source_balance_20261108',source_masses=list(MASSES),
        cases=[c.name for c in CASES],families=list(FAMILIES),initial_updates=320,
        target='Simulated arrival minus recorded day after sowing for DWD and C2D2 alike',
        fitting='Separate source-specific stage/location/year/record hierarchy, then declared source mass',
        benchmark='Original model parameters and observation operators remain preserved',
        evaluation=['record','source','location','zone_location','shared','DWD','C2D2'],
        common_support='Shared recorded years and source-stage-zone strata present in both sources',
        uncertainty='2000 whole-weather-cell exponential multiplier bootstrap replicates; fixed fits',
        source_only_tuning=True,test_response_selection=False,
        curvature_grid=[.25,.5,1.,2.,4.],budget_extensions='Existing source-only rule through 2560',
        manuscript_policy='Report balanced findings and material limitations; archive every result')
    if not protocol_path.exists():dump(protocol_path,protocol)
    elif json.loads(protocol_path.read_text())!=protocol:raise ValueError('Declared protocol changed')
    if args.case:
        fit_one(args.case,args.mass);return
    env=dict(os.environ,PYTHONPATH=str(ROOT/'code')+os.pathsep+str(ROOT),
        OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    def run(job):
        case,mass=job
        log=DEST/f'fit_{case}_dwd_{mass:g}.log'
        with log.open('a') as stream:
            subprocess.run([sys.executable,'-m','research.earths_future_revision.source_balance_fit',
                '--case',case,'--mass',str(mass)],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
        print('Completed '+case+f' DWD={mass:g}',flush=True)
    # Visit the three masses within each split before moving to another split.
    jobs=[(c.name,m) for c in CASES for m in MASSES]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:list(pool.map(run,jobs))


if __name__=='__main__':main()
