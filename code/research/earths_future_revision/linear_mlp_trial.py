"""Restartable matched linear + MLP trial; all original artifacts are read-only."""
from __future__ import annotations
import argparse
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
import gc,json,pickle,time
import numpy as np
import pandas as pd
from model.common.schema import STAGES
from model.prediction import _predict_artifact
from simulation.common.data import load_dataset,BASE,ROOT
from simulation.runner import design,split,dump
from data_paths import dataset_file
from .verification import sha
from . import linear_mlp_learning as learning

OUT=ROOT/'data/simulation_results/linear_mlp_trial_20261113'
FAMILY='linear_MLP'


def fitting_lengths(data,case,train,tune):
    result=np.asarray(data.lengths).copy()
    if case.protocol=='temporal':
        source=np.r_[train,tune]
        prefix=(pd.Timestamp(f'{case.cutoff}-01-01')-pd.to_datetime(data.units.sowing_date)).dt.days.to_numpy()
        result[source]=np.minimum(result[source],np.maximum(prefix[source],0))
    return result


def verify_complete(folder,signature):
    folder=Path(folder);record=json.loads((folder/'complete.json').read_text())
    if not record.get('complete') or record.get('signature')!=signature:
        raise ValueError('Changed experiment signature; choose a new output directory')
    for name,digest in record['files'].items():
        if not (folder/name).is_file() or sha(folder/name)!=digest:
            raise ValueError('Changed experiment artifact: '+name)
    return record


def signature_for(data,case,steps):
    frozen=BASE/'fits'/case.name
    source=[dataset_file(BASE,'manifest.json'),frozen/'bundle.pkl',frozen/'memberships.csv.gz',
        frozen/'stage_schedules.npz',frozen/'fit_receipt.json']
    # Bind every algorithm used for fitting/prediction without coupling the cache
    # to presentation/evaluation code that is developed after training starts.
    paths=[Path(learning.__file__),Path(__file__),ROOT/'data_paths.py']
    paths.extend(p for folder in ['model','simulation/common'] for p in (ROOT/folder).rglob('*.py'))
    return dict(case=asdict(case),max_updates=int(steps),family=FAMILY,
        sources={str(p):sha(p) for p in source},code={str(p):sha(p) for p in sorted(set(paths))})


def _validate_receipts(receipt,train,tune,target,expected):
    source=set(np.r_[train,tune])
    for key in ['final_source_units','normalization_units']:
        if set(receipt[key])!=set(expected) or not set(receipt[key])<=source or set(receipt[key])&set(target):
            raise ValueError('Source isolation or matched calibration support failed: '+key)
    for role,rows in receipt['teacher_memberships'].items():
        allowed=set(train) if role=='inner' else source
        for r in rows:
            if r.get('status')!='excluded_block':continue
            if (set(r['fit_units'])&set(r['held_units']) or
                set(r['fit_blocks'])&set(r['held_blocks']) or
                not (set(r['fit_units'])|set(r['held_units']))<=allowed or
                set(r['selection_fit_blocks'])&set(r['selection_tune_blocks'])):
                raise ValueError('Teacher group exclusion failed')
            if r['response']!='linear':raise ValueError('Nonlinear teacher in linear correction')


def run_case(data,case,out=OUT,steps=320):
    start=time.monotonic();out=Path(out)
    if out.resolve()==BASE.resolve():raise ValueError('Trial must not overwrite the original release')
    folder=out/'fits'/case.name;folder.mkdir(parents=True,exist_ok=True)
    signature=signature_for(data,case,steps)
    if (folder/'complete.json').exists():
        record=verify_complete(folder,signature)
        print(json.dumps(dict(case=case.name,status='verified_completed_fit')),flush=True)
        return record
    frozen=BASE/'fits'/case.name
    original_record=json.loads((frozen/'complete.json').read_text())
    if sha(frozen/'bundle.pkl')!=original_record['files']['bundle.pkl']:
        raise ValueError('Original fitted bundle checksum mismatch')
    with (frozen/'bundle.pkl').open('rb') as stream:original=pickle.load(stream)
    train,tune,target,excluded=split(data.units,case)
    source_lengths=fitting_lengths(data,case,train,tune)
    source_data=SimpleNamespace(**{**vars(data),'lengths':source_lengths})
    membership=data.units[['u','unit','source','site','weather_cell','random_group','block','year']].copy()
    membership['role']='excluded'
    for role,ids in [('training',train),('validation',tune),('test',target)]:
        membership.loc[membership.u.isin(ids),'role']=role
    old=pd.read_csv(frozen/'memberships.csv.gz')[['u','role']]
    pd.testing.assert_frame_equal(membership[['u','role']],old,check_dtype=False)
    membership.to_csv(folder/'memberships.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    original_t=original['models']['T']
    original_selected=original['receipts']['selected']['T']['selected_steps']
    if original['receipts']['seed']!=17+case.fold or original['receipts']['max_updates']!=steps:
        raise ValueError('Trial seed/budget does not match original source calibration')
    weights=folder/'bundle.pkl';fit_receipt=folder/'fit_receipt.json'
    if fit_receipt.exists():
        saved=json.loads(fit_receipt.read_text())
        if saved['signature']!=signature or saved['bundle_sha256']!=sha(weights):
            raise ValueError('Changed partial fit cache')
        with weights.open('rb') as stream:bundle=pickle.load(stream)
    else:
        print(json.dumps(dict(case=case.name,status='fitting',train=len(train),tune=len(tune),test=len(target))),flush=True)
        bundle=learning.fit_bundle(source_data,train,tune,original_t,original_selected,
            steps=steps,seed=17+case.fold)
        _validate_receipts(bundle['receipts'],train,tune,target,original['receipts']['final_source_units'])
        with weights.with_suffix('.tmp').open('wb') as stream:pickle.dump(bundle,stream,pickle.HIGHEST_PROTOCOL)
        weights.with_suffix('.tmp').replace(weights)
        dump(fit_receipt,dict(complete=True,signature=signature,bundle_sha256=sha(weights),fitting=bundle['receipts']))
    del source_data
    _validate_receipts(bundle['receipts'],train,tune,target,original['receipts']['final_source_units'])
    prediction=_predict_artifact(bundle['model'],data.raw,data.lengths,data.context,data.units,target)
    with np.load(frozen/'stage_schedules.npz') as reference:
        np.testing.assert_array_equal(target,reference['u'])
        baseline=_predict_artifact(original_t,data.raw,data.lengths,data.context,data.units,target)
        delta=np.abs(baseline-reference['T']);base_error=float(np.nanmax(delta,initial=0.))
        np.testing.assert_allclose(baseline,reference['T'],atol=1e-4,rtol=0,equal_nan=True)
    np.savez_compressed(folder/'stage_schedules.npz',u=target,stage_order=np.array(STAGES),linear_MLP=prediction)
    saved_ids=np.unique(np.r_[target[:3],target[-3:]])
    with weights.open('rb') as stream:restored=pickle.load(stream)
    replay=_predict_artifact(restored['model'],data.raw,data.lengths,data.context,data.units,saved_ids)
    at=pd.Index(target).get_indexer(saved_ids)
    replay_error=float(np.nanmax(abs(replay-prediction[at]),initial=0.))
    np.testing.assert_allclose(replay,prediction[at],atol=2e-4,rtol=0,equal_nan=True)
    for name in signature['sources']:
        if sha(name)!=signature['sources'][name]:raise ValueError('Original artifact changed during trial')
    record=dict(complete=True,signature=signature,case=asdict(case),family=FAMILY,
        train_units=len(train),validation_units=len(tune),test_units=len(target),excluded_units=len(excluded),
        selected_steps=bundle['receipts']['selected_steps'],source_isolation_passed=True,
        base_weights_frozen=True,base_schedule_replay_max_abs_d=base_error,
        saved_model_replay_max_abs_d=replay_error,saved_model_replay_tolerance_d=2e-4,
        source_fitting_weather_strictly_before=(case.cutoff if case.protocol=='temporal' else None),
        files={p.name:sha(p) for p in [weights,fit_receipt,folder/'memberships.csv.gz',folder/'stage_schedules.npz']},
        seconds=float(time.monotonic()-start))
    dump(folder/'complete.json',record)
    print(json.dumps(dict(case=case.name,status='complete',seconds=record['seconds'],updates=record['selected_steps'])),flush=True)
    del bundle,original,restored,prediction,baseline;gc.collect()
    return record


def run(names=None,out=OUT,steps=320):
    data=load_dataset();cases=design()
    if names:
        cases=[c for c in cases if c.name in set(names)]
        if {c.name for c in cases}!=set(names):raise ValueError('Unknown trial case')
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    dump(out/'design.json',dict(families=['T','linear_MLP','nonlinear_T','residual_MLP'],
        primary_hypothesis='MLP held-out MAE gain is larger on linear than beta base',
        cases=[dict(name=c.name,**asdict(c)) for c in design()],max_updates=steps,
        original_base_parameters_frozen=True,active_manuscript_changed=False))
    return [run_case(data,c,out,steps) for c in cases]


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--case',nargs='+');p.add_argument('--out',type=Path,default=OUT)
    args=p.parse_args();run(args.case,args.out)
