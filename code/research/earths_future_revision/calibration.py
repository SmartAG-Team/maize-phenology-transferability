"""Source-only calibration and independently held-out warm-weather evidence.

The primary paper fits are immutable.  This module writes separate sensitivity
experiments and never uses an outer-test response for model selection.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import pickle
import time

import numpy as np
import pandas as pd
import torch

from model.common.observation import OrderedStageLink
from model.common.schema import N_STAGES, STAGES
from model.common.state import _load_state, _state
from model.prediction import _predict_artifact
from simulation.common.data import load_dataset
from simulation.common.io import serializable
from simulation.common.metrics import stage_interval_error
from simulation.common.objectives import _link_probability, range_nll
from simulation.common.observations import _admit, _weights
from simulation.common.selection import _candidates
from simulation.common.thermal import _Thermal, _initial, _thermal_fit
from simulation.runner import Case, split

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'data/simulation_results/earths_future_revision_20261101/calibration'
CURVATURES = (.03125, .0625, .125, .25, .5, 1., 2., 4.)
WARM_THRESHOLD_C = 19.
WARM_WINDOW_DAYS = 120
SEED = 171101


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(serializable(value), indent=2, allow_nan=False) + '\n')


def record_cache_contract(folder, signature):
    """Bind cached artifacts to an explicit experiment, input and code identity."""
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    target=folder/'cache_contract.json'
    signature=serializable(signature)
    if target.exists() and json.loads(target.read_text())['signature']!=signature:
        raise ValueError('Incompatible calibration cache; use a new output directory')
    files={str(p.relative_to(folder)):sha(p) for p in sorted(folder.rglob('*'))
           if p.is_file() and p!=target}
    write_json(target,dict(signature=signature,files=files))


def validate_cache_contract(folder, signature):
    """Reject stale budgets, changed inputs/code and tampering before reuse."""
    folder=Path(folder);target=folder/'cache_contract.json'
    if not target.exists():
        if folder.exists() and any(p.is_file() for p in folder.rglob('*')):
            raise ValueError('Unbound calibration cache; explicit verified binding is required')
        return
    contract=json.loads(target.read_text())
    if contract['signature']!=serializable(signature):
        raise ValueError('Incompatible calibration cache budget, inputs or code; use a new output directory')
    actual={str(p.relative_to(folder)) for p in folder.rglob('*') if p.is_file() and p!=target}
    extra=actual-set(contract['files'])
    if extra:
        raise ValueError('Unbound calibration cache artifact: '+', '.join(sorted(extra)))
    for name,digest in contract['files'].items():
        path=folder/name
        if not path.is_file() or sha(path)!=digest:
            raise ValueError('Changed calibration cache artifact: '+str(path))


def calibration_cache_signature(data, part, max_steps=1280):
    """Fingerprint actual aligned arrays/tables and every model/fitting source."""
    inputs={}
    for name in ['raw','lengths','context']:
        value=np.ascontiguousarray(getattr(data,name))
        digest=hashlib.sha256()
        digest.update(str((value.shape,value.dtype.str)).encode())
        digest.update(memoryview(value).cast('B'))
        inputs[name]=digest.hexdigest()
    for name in ['units','dates','visits','labels']:
        frame=getattr(data,name)
        digest=hashlib.sha256()
        digest.update(str([(str(c),str(t)) for c,t in frame.dtypes.items()]).encode())
        digest.update(pd.util.hash_pandas_object(frame,index=True).to_numpy().tobytes())
        inputs[name]=digest.hexdigest()
    paths=[p for base in ['model','simulation'] for p in (ROOT/base).rglob('*.py')
           if '__pycache__' not in p.parts]
    paths.extend([Path(__file__),ROOT/'model/common/reference_parameters.json',ROOT/'data_paths.py',
                  ROOT/'code/research/iowa_beta_qc/day_metrics.py'])
    code={str(p.relative_to(ROOT)):sha(p) for p in sorted(set(paths))}
    settings=(dict(max_steps=int(max_steps),budgets=[320,int(max_steps)],curvatures=CURVATURES,
                   spatial_folds=5,seed=17,joint_weight=.25) if part=='spatial' else
              dict(max_steps=320,threshold_c=WARM_THRESHOLD_C,window_days=WARM_WINDOW_DAYS,
                   seed=SEED,joint_weight=.25))
    return dict(part=part,settings=settings,inputs=inputs,code=code)


def bind_existing_caches(data,out=OUT,max_steps=1280):
    """One explicit migration of the independently verified pre-contract release."""
    out=Path(out)
    summary_path=out/'summary.json'
    previous=json.loads(summary_path.read_text())
    if not previous.get('complete'):
        raise ValueError('Only a complete verified legacy release can be bound')
    # The guard patch changes this module; every other recorded source must match.
    for name,digest in previous['source_sha256'].items():
        path=ROOT/name
        if path.resolve()!=Path(__file__).resolve() and sha(path)!=digest:
            raise ValueError('Changed legacy calibration input or fitting code: '+name)
    for name,digest in previous['output_sha256'].items():
        if sha(out/name)!=digest:
            raise ValueError('Changed legacy calibration artifact: '+name)
    for complete in sorted((out/'spatial').glob('spatial*/complete.json')):
        if json.loads(complete.read_text())['budgets']!=[320,max_steps]:
            raise ValueError('Incompatible calibration cache budget in '+str(complete))
    receipt=json.loads((out/'warm_weather/fit_receipt.json').read_text())
    if receipt['max_updates']!=320:
        raise ValueError('Incompatible warm-weather calibration cache budget')
    for part in ['spatial','warm_weather']:
        signature=calibration_cache_signature(data,part,max_steps)
        if (out/part/'cache_contract.json').exists():
            validate_cache_contract(out/part,signature)
        else:
            record_cache_contract(out/part,signature)
    write_json(out/'cache_binding.json',dict(
        migration='Explicit binding of independently audited pre-contract artifacts; no parameters or memberships changed',
        previous_summary_sha256=sha(summary_path),previous_source_sha256=previous['source_sha256'],
        verified_legacy_outputs=len(previous['output_sha256'])))


def warm_domain_split(units, exposure, *, threshold=WARM_THRESHOLD_C, seed=SEED):
    """Hold every connected group containing a predeclared warm-weather unit."""
    exposure = np.asarray(exposure, float)
    if len(units) != len(exposure) or not np.isfinite(exposure).all():
        raise ValueError('One finite weather-only exposure per unit required')
    if not np.array_equal(units.u.to_numpy(), np.arange(len(units))):
        raise ValueError('Contiguous, weather-aligned unit identifiers required')
    direct = units.u[exposure >= threshold].to_numpy(int)
    target_groups = set(units.loc[units.u.isin(direct), 'random_group'])
    target = units.u[units.random_group.isin(target_groups)].to_numpy(int)
    source = ~units.random_group.isin(target_groups)
    groups = np.array(sorted(units.loc[source, 'random_group'].unique()), dtype=object)
    if len(groups) < 2 or not len(target):
        raise ValueError('At least two source groups and one warm target group required')
    np.random.default_rng(seed).shuffle(groups)
    tuning = set(groups[:max(1, int(np.ceil(.2 * len(groups))))])
    train = units.u[source & ~units.random_group.isin(tuning)].to_numpy(int)
    tune = units.u[source & units.random_group.isin(tuning)].to_numpy(int)
    for left, right in [(train, tune), (train, target), (tune, target)]:
        if set(units.loc[left, 'random_group']) & set(units.loc[right, 'random_group']):
            raise ValueError('Linked trial/location-year groups overlap')
        if set(units.loc[left, 'block']) & set(units.loc[right, 'block']):
            raise ValueError('Calibration block groups overlap')
    assert exposure[np.r_[train, tune]].max() < threshold
    return train, tune, target, direct


def calendar_schedule(thresholds, lengths, *, ids=None, raw=None, extensions=False):
    """Ordered days after sowing; daily weather has no effect on the prediction."""
    thresholds = np.asarray(thresholds, float)
    lengths = np.asarray(lengths, int)
    ids = np.arange(len(lengths)) if ids is None else np.asarray(ids, int)
    if thresholds.shape != (N_STAGES,) or not np.isfinite(thresholds).all() or (np.diff(thresholds) < 0).any():
        raise ValueError('Seventeen finite ordered calendar thresholds required')
    values = np.broadcast_to(thresholds, (len(ids), N_STAGES)).copy()
    return values if extensions else np.where(values < lengths[ids, None], values, np.nan)


def choose_source_candidate(trials):
    """Select on inner availability and mixed loss; test scores are ignored."""
    eligible = [row for row in trials if row.get('selection_eligible', True)]
    if not eligible:
        raise ValueError('No eligible source-validation candidates')
    return min(eligible, key=lambda row: (row['invalid_fraction'], row['combined_selection_loss'],
                                          row.get('selected_steps', row.get('step', 0)), row.get('curvature', 0.)))


def assert_source_isolation(receipt, source_ids, target_ids):
    source, target = set(map(int, source_ids)), set(map(int, target_ids))
    for key in ['final_source_units', 'normalization_units']:
        seen = set(map(int, receipt.get(key, [])))
        if seen & target or not seen <= source:
            raise ValueError('A target unit entered source fitting or normalization')
    for stage in receipt.get('teacher_memberships', {}).values():
        for row in stage:
            for key in ['fit_units', 'held_units', 'selection_fit_units', 'selection_tune_units']:
                if not set(map(int, row.get(key, []))) <= source:
                    raise ValueError('A target unit entered nested source fitting')


def observation_errors(labels, schedules, ids):
    ids = np.asarray(ids, int)
    index = pd.Index(ids).get_indexer(labels.u)
    if (index < 0).any():
        raise ValueError('Every scored observation needs its own predicted schedule')
    schedule = np.asarray(schedules)[index]
    heads, days = labels.stage_index.to_numpy(int), labels.elapsed_days.to_numpy(float)
    exact = labels.observation_role.isin(['stage_onset_date', 'onset', 'stage_date', 'date']).to_numpy()
    result = stage_interval_error(schedule, heads, days)
    result[exact] = schedule[np.arange(len(labels)), heads][exact] - days[exact]
    return result


def match_primary_records(new, frozen):
    """Join immutable independent-test errors by unique observation identities."""
    old = frozen[frozen.protocol.eq('spatial')].copy()
    if not new.label_id.is_unique or not old.label_id.is_unique:
        raise ValueError('Independent-test observation identities must be unique')
    columns = {'T_error_days':'frozen_linear_error_d', 'nonlinear_T_error_days':'frozen_beta_error_d',
               'residual_MLP_error_days':'frozen_MLP_error_d'}
    old = old[['label_id','u',*columns]].rename(columns={'u':'frozen_u',**columns})
    result = new.merge(old,on='label_id',how='left',validate='one_to_one')
    if result.frozen_u.isna().any() or not np.array_equal(result.u,result.frozen_u):
        raise ValueError('Frozen and new test-observation identities do not match')
    return result.drop(columns='frozen_u')


def matched_primary_analysis(out=OUT):
    from research.iowa_beta_qc.day_metrics import clustered_estimates
    out=Path(out)
    new=pd.read_csv(out/'spatial_predictions.csv.gz')
    path=ROOT/'data/simulation_results/iowa_beta_qc_20261029/analysis/day_predictions.csv.gz'
    old=pd.read_csv(path,usecols=['label_id','u','protocol','T_error_days','nonlinear_T_error_days','residual_MLP_error_days'])
    matched=match_primary_records(new,old)
    columns=[name for name in matched if name.endswith('_error_d')]
    matched['matched_primary_finite']=np.isfinite(matched[columns]).all(axis=1)
    rows=[]
    for source,q in [('all',matched),*list(matched.groupby('source'))]:
        q=q[q.matched_primary_finite]
        errors=q[columns].to_numpy(float)
        estimates=clustered_estimates(q,np.c_[abs(errors),errors],2000)
        for i,metric in enumerate(['mae_d','bias_d']):
            for j,column in enumerate(columns):
                rows.append(dict(source=source,model=column.removesuffix('_error_d'),metric=metric,
                    **estimates[i*len(columns)+j]))
        reference=q.frozen_beta_error_d.abs().to_numpy()
        delta=np.column_stack([q[column].abs().to_numpy()-reference for column in columns])
        estimates=clustered_estimates(q,delta,2000)
        for column,estimate in zip(columns,estimates):
            rows.append(dict(source=source,model=column.removesuffix('_error_d'),
                             metric='mae_minus_frozen_beta_d',**estimate))
    matched.to_csv(out/'spatial_primary_matched_predictions.csv.gz',index=False,
                   compression={'method':'gzip','mtime':0})
    pd.DataFrame(rows).to_csv(out/'spatial_primary_matched_scores.csv',index=False)
    return rows


def _calendar_selection(artifact, link, cache, dates, visits, weight):
    ids = np.unique(np.r_[dates.u.to_numpy(int), visits.u.to_numpy(int)])
    values = calendar_schedule(artifact['thresholds'], cache['lengths'], ids=ids)
    lookup = {int(u): i for i, u in enumerate(ids)}
    loss, missing, count = 0., 0, 0
    result = {'date_mae': None, 'visit_nll': None}
    if len(dates):
        prediction = values[dates.u.map(lookup).to_numpy(), dates['head'].to_numpy(int)]
        finite = np.isfinite(prediction)
        w = _weights(dates)
        mae = float(np.dot(w[finite], abs(prediction[finite] - dates.observed.to_numpy()[finite])) / w[finite].sum()) if finite.any() else None
        result['date_mae'] = mae
        loss += mae / 10 if mae is not None else 1e6
        missing += int((~finite).sum()); count += len(dates)
    if len(visits) and weight > 0:
        selected = np.nan_to_num(values[visits.u.map(lookup).to_numpy()], nan=10000.)
        with torch.no_grad():
            probability = _link_probability(link, selected, visits)
            error = range_nll(probability, visits._lo.to_numpy(), visits._hi.to_numpy()).numpy()
        result['visit_nll'] = float(np.dot(_weights(visits, True), error))
        loss += weight * result['visit_nll']; count += len(visits)
    result.update(invalid_fraction=missing / max(count, 1), combined_selection_loss=loss, labels=count)
    return result


def fit_calendar(cache, dates, visits, *, steps=1280, seed=SEED, tune=None, fixed=False, joint_weight=.25):
    """Same ordered-gap parameterization, minibatches and mixed loss as thermal."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    # _initial interprets progress as reaching day d at array index d.
    progress = np.broadcast_to(np.arange(cache['raw'].shape[1], dtype=np.float32),
                               (len(cache['raw']), cache['raw'].shape[1]))
    model, link = _Thermal(_initial(progress, dates)), OrderedStageLink()
    optim = torch.optim.Adam([*model.parameters(), *link.parameters()], lr=.008)
    dw, vw = _weights(dates), _weights(visits, True)
    history, states = [], {}
    for step in range(steps + 1):
        if step:
            dq = dates.iloc[rng.choice(len(dates), min(256, max(32, len(dates))), replace=True, p=dw)] if len(dates) else dates
            vq = visits.iloc[rng.choice(len(visits), min(128, max(32, len(visits))), replace=True, p=vw)] if len(visits) and joint_weight > 0 else visits.iloc[:0]
            loss = model.demands().sum() * 0
            if len(dq):
                prediction = model.demands()[torch.tensor(dq['head'].to_numpy())]
                loss = loss + (prediction - torch.tensor(dq.observed.to_numpy(), dtype=torch.float32)).abs().mean() / 10
            if len(vq):
                values = model.demands()[None].expand(len(vq), -1)
                probability = _link_probability(link, values, vq)
                loss = loss + joint_weight * range_nll(probability, vq._lo.to_numpy(), vq._hi.to_numpy()).mean() + link.penalty()
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite calendar comparator objective')
            optim.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_([*model.parameters(), *link.parameters()], 5)
            optim.step()
        if (fixed and step == steps) or (not fixed and step in _candidates(steps)):
            artifact = dict(kind='calendar', thresholds=model.demands().detach().numpy().copy(),
                            calibration_updates=step, units='days_after_sowing')
            score = dict(invalid_fraction=0., combined_selection_loss=0.) if tune is None else _calendar_selection(
                artifact, link, cache, *tune, joint_weight)
            history.append(dict(step=step, selected_steps=step, selection_eligible=step > 0 or steps == 0, **score))
            states[step] = (artifact, _state(link))
    chosen = choose_source_candidate(history)
    artifact, state = states[chosen['step']]
    return artifact, state, chosen['step'], history


def _predict(model, cache, ids):
    if model['kind'] == 'calendar':
        return calendar_schedule(model['thresholds'], cache['lengths'], ids=ids)
    return _predict_artifact(model, cache['raw'], cache['lengths'], cache['context'], cache['units'], ids)


def _score_predictions(data, target, predictions, *, case, out):
    from research.iowa_beta_qc.day_metrics import clustered_estimates
    labels = data.labels[data.labels.u.isin(target)].copy()
    export = labels[['label_id', 'u', 'source', 'weather_cell', 'year', 'stage', 'stage_index',
                     'observation_role', 'elapsed_days']].copy()
    for name, schedules in predictions.items():
        export[name + '_error_d'] = observation_errors(labels, schedules, target)
    columns = [name + '_error_d' for name in predictions]
    common = np.isfinite(export[columns]).all(axis=1)
    export['common_finite'] = common
    rows = []
    scopes = [('all', export), *list(export.groupby('source'))]
    for source, q in scopes:
        matched = q[q.common_finite]
        if len(matched):
            error = matched[columns].to_numpy(float)
            estimates = clustered_estimates(matched, np.c_[abs(error), error], 1000)
            for i, metric in enumerate(['mae_d', 'bias_d']):
                for j, name in enumerate(predictions):
                    rows.append(dict(case=case, source=source, model=name, metric=metric,
                                     cohort='all_compared_models_finite', **estimates[i*len(predictions)+j]))
        for name in predictions:
            finite = np.isfinite(q[name + '_error_d'])
            rows.append(dict(case=case, source=source, model=name, metric='availability',
                             cohort='all_eligible_observations', value=float(finite.mean()),
                             low=None, high=None, observations=len(q), locations=q.weather_cell.nunique()))
        if 'nonlinear_T' in predictions and len(matched):
            reference=matched.nonlinear_T_error_d.abs().to_numpy()
            differences=np.column_stack([matched[name+'_error_d'].abs().to_numpy()-reference for name in predictions])
            for name,estimate in zip(predictions,clustered_estimates(matched,differences,2000)):
                rows.append(dict(case=case,source=source,model=name,metric='mae_minus_beta_d',
                    cohort='all_compared_models_finite',**estimate))
    export.to_csv(out/'predictions.csv.gz', index=False, compression={'method':'gzip','mtime':0})
    pd.DataFrame(rows).to_csv(out/'scores.csv', index=False)
    return rows


def run_curvature(data, out=OUT, max_steps=1280):
    out = Path(out)/'spatial'; out.mkdir(parents=True, exist_ok=True)
    signature=calibration_cache_signature(data,'spatial',max_steps)
    validate_cache_contract(out,signature)
    if not (out/'cache_contract.json').exists():record_cache_contract(out,signature)
    torch.set_num_threads(2)
    cache = dict(raw=data.raw, lengths=data.lengths, context=data.context, units=data.units, progress={})
    all_scores, all_history, selected_rows = [], [], []
    for fold in range(5):
        case = Case('spatial', fold)
        folder = out/case.name; folder.mkdir(exist_ok=True)
        complete = folder/'complete.json'
        if complete.exists():
            print('Reusing verified sensitivity', case.name, flush=True)
            all_scores.extend(pd.read_csv(folder/'scores.csv').to_dict('records'))
            all_history.extend(pd.read_csv(folder/'inner_history.csv').to_dict('records'))
            selected_rows.extend(json.loads(complete.read_text())['selected'])
            continue
        train, tune, target, excluded = split(data.units, case)
        source = np.union1d(train, tune)
        membership = data.units[['u','unit','source','random_group','weather_cell']].copy()
        membership['role'] = 'excluded'
        for name, ids in [('training',train),('validation',tune),('test',target)]:
            membership.loc[membership.u.isin(ids),'role'] = name
        membership.to_csv(folder/'memberships.csv.gz',index=False,compression={'method':'gzip','mtime':0})
        record_cache_contract(out,signature)
        td,tv = _admit(data.dates,data.visits,train,data.lengths,data.units)
        vd,vv = _admit(data.dates,data.visits,tune,data.lengths,data.units)
        sd,sv = _admit(data.dates,data.visits,source,data.lengths,data.units)
        history=[]
        for curvature in CURVATURES:
            history_file=folder/f'inner_k{curvature:g}.json'
            if history_file.exists():
                hist=json.loads(history_file.read_text())
            else:
                print('Curvature fit',case.name,curvature,'budget',max_steps,flush=True)
                _,_,_,hist=_thermal_fit(cache,td,tv,'beta',curvature,.25,max_steps,17+fold,(vd,vv))
                write_json(history_file,hist)
                record_cache_contract(out,signature)
            history.extend(dict(case=case.name,model='beta',**row) for row in hist)
        _,_,_,calendar_history=fit_calendar(cache,td,tv,steps=max_steps,seed=17+fold,tune=(vd,vv))
        history.extend(dict(case=case.name,model='calendar',curvature=None,**row) for row in calendar_history)
        models,chosen_rows={},[]
        for budget in [320,max_steps]:
            candidates=[row for row in history if row['model']=='beta' and row['step']<=budget]
            chosen=choose_source_candidate(candidates)
            name=f'beta_expanded_{budget}'
            model,_,_,_=_thermal_fit(cache,sd,sv,'beta',chosen['curvature'],.25,chosen['step'],17+fold,fixed=True)
            models[name]=model
            chosen_rows.append(dict(case=case.name,model=name,budget=budget,**{k:chosen[k] for k in
                ['curvature','step','invalid_fraction','combined_selection_loss','date_mae','visit_nll']}))
            chosen_cal=choose_source_candidate([row for row in calendar_history if row['step']<=budget])
            name=f'calendar_{budget}'
            models[name],_,_,_=fit_calendar(cache,sd,sv,steps=chosen_cal['step'],seed=17+fold,fixed=True)
            chosen_rows.append(dict(case=case.name,model=name,budget=budget,curvature=None,**{k:chosen_cal.get(k) for k in
                ['step','invalid_fraction','combined_selection_loss','date_mae','visit_nll']}))
        predictions={name:_predict(model,cache,target) for name,model in models.items()}
        np.savez_compressed(folder/'stage_schedules.npz',u=target,stage_order=np.asarray(STAGES),**predictions)
        with (folder/'models.pkl').open('wb') as f:pickle.dump(models,f,pickle.HIGHEST_PROTOCOL)
        rows=_score_predictions(data,target,predictions,case=case.name,out=folder)
        pd.DataFrame(history).to_csv(folder/'inner_history.csv',index=False)
        write_json(complete,dict(complete=True,case=case.name,selected=chosen_rows,
            source_units=len(source),test_units=len(target),fitting_units=len(train),tuning_units=len(tune),
            selection='Source-only lexicographic unavailable fraction then mixed weighted loss',
            source_target_groups_disjoint=True,curvature_grid=CURVATURES,budgets=[320,max_steps]))
        record_cache_contract(out,signature)
        all_scores.extend(rows);all_history.extend(history);selected_rows.extend(chosen_rows)
        print('Completed calibration sensitivity',case.name,flush=True)
        gc.collect()
    pd.DataFrame(all_scores).to_csv(out.parent/'spatial_fold_scores.csv',index=False)
    pd.DataFrame(all_history).to_csv(out.parent/'curvature_inner_history.csv',index=False)
    pd.DataFrame(selected_rows).to_csv(out.parent/'selected_candidates.csv',index=False)
    parts=[pd.read_csv(folder/'predictions.csv.gz') for folder in sorted(out.glob('spatial*')) if (folder/'complete.json').exists()]
    combined=pd.concat(parts,ignore_index=True)
    if not combined.label_id.is_unique:raise ValueError('Independent spatial test labels repeat')
    from research.iowa_beta_qc.day_metrics import clustered_estimates
    score_rows=[]
    names=[c.removesuffix('_error_d') for c in combined if c.endswith('_error_d')]
    for source,q in [('all',combined),*list(combined.groupby('source'))]:
        common=q[q.common_finite]
        errors=common[[n+'_error_d' for n in names]].to_numpy(float)
        estimates=clustered_estimates(common,np.c_[abs(errors),errors],2000)
        for i,metric in enumerate(['mae_d','bias_d']):
            for j,name in enumerate(names):
                score_rows.append(dict(source=source,model=name,metric=metric,**estimates[i*len(names)+j]))
    combined.to_csv(out.parent/'spatial_predictions.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    pd.DataFrame(score_rows).to_csv(out.parent/'spatial_scores.csv',index=False)
    return dict(selected=selected_rows,scores=score_rows)


def run_warm(data,out=OUT):
    from simulation.calibration import fit_bundle
    out=Path(out)/'warm_weather';out.mkdir(parents=True,exist_ok=True)
    signature=calibration_cache_signature(data,'warm_weather')
    validate_cache_contract(out,signature)
    if not (out/'cache_contract.json').exists():record_cache_contract(out,signature)
    cache=dict(raw=data.raw,lengths=data.lengths,context=data.context,units=data.units,progress={})
    exposure=data.raw[:,:WARM_WINDOW_DAYS,:2].mean((1,2))
    train,tune,target,direct=warm_domain_split(data.units,exposure)
    source=np.union1d(train,tune)
    protocol=dict(definition='Mean of daily (Tmin+Tmax)/2 over first 120 days after sowing >=19 C; no response-derived threshold',
        threshold_c=WARM_THRESHOLD_C,window_days=WARM_WINDOW_DAYS,seed=SEED,
        target_policy='Whole connected weather-cell/year/trial group containing any directly warm sequence',
        source_policy='All groups with no directly warm sequence; independent 20% source-group tuning',
        interpretation='Warm-weather hindcast holdout within observed European data; not validation of future counterfactual responses',
        source_units=len(source),training_units=len(train),tuning_units=len(tune),
        target_group_units=len(target),direct_warm_units=len(direct),
        covariate_support={role:dict(min_c=float(exposure[ids].min()),max_c=float(exposure[ids].max()),
            source_counts=data.units.iloc[ids].source.value_counts().to_dict()) for role,ids in
            [('training',train),('tuning',tune),('target_group',target),('direct_warm',direct)]})
    protocol_path=out/'protocol_before_fit.json'
    if protocol_path.exists() and json.loads(protocol_path.read_text())!=serializable(protocol):
        raise ValueError('Predeclared holdout protocol changed')
    if not protocol_path.exists():write_json(protocol_path,protocol)
    membership=data.units[['u','unit','source','random_group','weather_cell','year']].copy()
    membership['first120_mean_temperature_c']=exposure
    membership['direct_warm']=membership.u.isin(direct)
    membership['role']='test'
    membership.loc[membership.u.isin(train),'role']='training'
    membership.loc[membership.u.isin(tune),'role']='validation'
    membership.to_csv(out/'memberships.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    record_cache_contract(out,signature)
    bundle_path=out/'mlp_bundle.pkl'
    if bundle_path.exists():
        with bundle_path.open('rb') as f:bundle=pickle.load(f)
    else:
        print('Starting full-source warm-domain MLP and nested beta fit',flush=True)
        bundle=fit_bundle(data.raw,data.lengths,data.context,data.units,data.dates,data.visits,
            train,tune,joint_weight=.25,seed=SEED,steps=320,family='residual_MLP')
        with bundle_path.open('wb') as f:pickle.dump(bundle,f,pickle.HIGHEST_PROTOCOL)
        record_cache_contract(out,signature)
    assert_source_isolation(bundle['receipts'],source,target)
    write_json(out/'fit_receipt.json',bundle['receipts'])
    models={'nonlinear_T':bundle['models']['residual_MLP']['base'],'residual_MLP':bundle['models']['residual_MLP']}
    td,tv=_admit(data.dates,data.visits,train,data.lengths,data.units)
    vd,vv=_admit(data.dates,data.visits,tune,data.lengths,data.units)
    sd,sv=_admit(data.dates,data.visits,source,data.lengths,data.units)
    extras=out/'extra_models.pkl'
    if extras.exists():
        with extras.open('rb') as f:models.update(pickle.load(f))
    else:
        extra={}
        _,_,count,_=_thermal_fit(cache,td,tv,'linear',1.,.25,320,SEED,(vd,vv))
        extra['T'],_,_,_=_thermal_fit(cache,sd,sv,'linear',1.,.25,count,SEED,fixed=True)
        _,_,count,history=fit_calendar(cache,td,tv,steps=320,seed=SEED,tune=(vd,vv))
        extra['calendar'],_,_,_=fit_calendar(cache,sd,sv,steps=count,seed=SEED,fixed=True)
        with extras.open('wb') as f:pickle.dump(extra,f,pickle.HIGHEST_PROTOCOL)
        write_json(out/'calendar_selection.json',history);models.update(extra)
        record_cache_contract(out,signature)
    predictions={name:_predict(model,cache,target) for name,model in models.items()}
    np.savez_compressed(out/'stage_schedules.npz',u=target,stage_order=np.asarray(STAGES),**predictions)
    rows=_score_predictions(data,target,predictions,case='warm_group_holdout',out=out)
    direct_folder=out/'direct_warm';direct_folder.mkdir(exist_ok=True)
    at=pd.Index(target).get_indexer(direct)
    direct_rows=_score_predictions(data,direct,{name:value[at] for name,value in predictions.items()},
                                   case='direct_warm_weather',out=direct_folder)
    write_json(out/'complete.json',dict(complete=True,protocol=protocol,protocol_sha256=sha(protocol_path),
        target_response_used_for_selection=False,normalization_source_only=True,
        nested_teachers_source_only=True,stage_order=STAGES,groups_disjoint=True,
        scores=rows,direct_warm_scores=direct_rows))
    record_cache_contract(out,signature)
    return dict(protocol=protocol,scores=rows,direct_warm_scores=direct_rows)


def build_summary(out=OUT):
    out=Path(out)
    write_json(out/'variables.json',dict(
        calibration='Five original buffered spatial outer splits, with original train/validation/test identities preserved. New artifacts are separate from primary fits.',
        beta_curvature='Dimensionless exponent; candidates 0.03125,0.0625,0.125,0.25,0.5,1,2,4; fixed cardinal temperatures8,30,44 C and peak22 equivalent degree-days/day.',
        beta_thresholds='Seventeen positive ordered cumulative thresholds in equivalent thermal-time units, jointly refitted on all eligible source rows after source-only selection.',
        calendar_thresholds='Seventeen positive ordered days after sowing, jointly estimated with the same hierarchical date-MAE/10 +0.25 assessment-NLL objective; weather invariant.',
        optimization='Identical candidate budgets through1,280 Adam updates; checkpoints0,80,160,320,640,1280; zero-step diagnostic ineligible for thermal and calendar positive-budget fits.',
        selection='Lexicographic source-validation missing dated-prediction fraction, then hierarchical date-MAE/10 +0.25 assessment NLL. Availability-first selection can worsen equal-record held-out MAE.',
        spatial_primary_matched_scores='Equal-record errors on identical label IDs finite under all compared sensitivity and frozen models; bootstrap resamples entire weather cells2,000times.',
        error_d='d; simulated minus observed arrival for stage_onset_date; nearest predicted occupancy-interval point minus assessment day for stage_at_visit; missing arrivals remainNaN.',
        mae_minus_frozen_beta_d='Paired difference in absolute errors on the matched original spatial cohort; positive values mean worse than frozen original beta.',
        warm_first120_mean_temperature_c='C; mean daily(Tmin+Tmax)/2 during the first120days after sowing. Fixed19C boundary declared before refitting and never estimated from response values.',
        warm_group_membership='All linked weather-cell/year/trial groups containing any >=19C unit are excluded from source training,tuning,normalization and nested beta teachers.',
        warm_direct='Only directly >=19C units scored; linked-group additions scored separately. Historical realized-weather hindcast task.',
        uncertainty='95%whole-weather-cell bootstrap intervals conditional on fixed fitted models; omit source reprocessing,parametric refitting and between-cell residual dependence.',
        reference_climate_sensitivity='Saved independent intervention from original spatial folds; dailyweather+2C with fixed1981–2010MAT versus dailyweather+2C andMAT+2C. A fitted geographic climate association is not physiological adaptation.',
        reproduction='PYTHONPATH=code:. JOINT_EUROPE_DEVICE=cpu .venv/bin/python -m research.earths_future_revision.calibration --part all'))
    summary=dict(complete=False,primary_fits_unchanged=True,curvature_grid=CURVATURES,
        estimand='Additional source-only calibration sensitivities and an independent warm-weather hindcast holdout',
        uncertainty='Whole-weather-cell bootstrap intervals conditional on fitted models; finite tested budgets and curvature grid',
        limits=['Warm-weather holdout does not identify physiological temperature responses or validate future climates.',
                'Calendar comparator diagnoses predictive information in thermal weather under this pooled observation framework.',
                'If selection remains at the smallest curvature, an interior optimum remains unidentified.'])
    if (out/'spatial_predictions.csv.gz').exists():
        summary['matched_primary_comparison']=matched_primary_analysis(out)
    for name in ['spatial_scores.csv','selected_candidates.csv']:
        if (out/name).exists():
            frame=pd.read_csv(out/name).astype(object)
            summary[name.removesuffix('.csv')]=frame.where(pd.notna(frame),None).to_dict('records')
    parameters={}
    for path in sorted((out/'spatial').glob('spatial*/models.pkl')):
        if not (path.parent/'complete.json').exists():continue
        with path.open('rb') as stream:models=pickle.load(stream)
        parameters[path.parent.name]={name:serializable(model) for name,model in models.items()
            if name.startswith('beta_expanded_')}
    if parameters:write_json(out/'selected_beta_parameters.json',parameters)
    from model.beta_thermal.model import beta_rate
    temperatures=np.array([8.,10.,12.,15.,20.,25.,30.,35.,40.,44.])
    response=pd.DataFrame({'temperature_c':temperatures})
    for curvature in CURVATURES:
        response[f'beta_k{curvature:g}_relative_to25']=beta_rate(temperatures,curvature)/beta_rate(25.,curvature)
    response.to_csv(out/'response_shapes.csv',index=False)
    warm=out/'warm_weather/complete.json'
    if warm.exists():summary['warm_weather']=json.loads(warm.read_text())
    # Existing intervention evidence is copied by value, with original provenance retained.
    sensitivity=ROOT/'data/simulation_results/iowa_large_area_20261030/window_response_scores.csv'
    if sensitivity.exists():
        frame=pd.read_csv(sensitivity)
        summary['reference_climate_sensitivity_source']=str(sensitivity.relative_to(ROOT))
        frame=frame[frame.family.eq('residual_MLP') & frame.window.eq('VT_to_R6') & frame.metric.isin(['weather','both'])]
        summary['reference_climate_duration_sensitivity']=frame.to_dict('records')
    summary['complete']=bool('spatial_scores' in summary and 'warm_weather' in summary)
    from data_paths import dataset_file
    from simulation.common.data import BASE
    sources=[Path(__file__),ROOT/'model/common/reference_parameters.json',ROOT/'simulation/calibration.py',
        ROOT/'simulation/common/thermal.py',ROOT/'simulation/common/teachers.py',
        Path(dataset_file(BASE,'manifest.json')),Path(dataset_file(BASE,'units.csv.gz')),
        Path(dataset_file(BASE,'labels.csv.gz')),
        ROOT/'data/simulation_results/iowa_beta_qc_20261029/analysis/day_predictions.csv.gz']
    if sensitivity.exists():sources.append(sensitivity)
    summary['source_sha256']={str(p.relative_to(ROOT)):sha(p) for p in sources}
    summary['output_sha256']={str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*'))
        if p.is_file() and p.name not in ['summary.json','verification.json']}
    write_json(out/'summary.json',summary)
    write_json(out/'verification.json',dict(complete=summary['complete'],checks=['source-only calibration selection',
        'preserved original spatial membership','disjoint connected warm-test groups','target exclusion from normalization and teachers',
        'calendar weather invariance','explicit missing stage arrivals'],source_sha256=summary['source_sha256'],output_sha256=summary['output_sha256']))
    return summary


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--part',choices=['all','curvature','warm','summary'],default='all')
    parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--max-steps',type=int,default=1280)
    parser.add_argument('--bind-existing-cache',action='store_true',
        help='Explicitly bind the complete audited pre-contract release without refitting')
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.part!='summary':
        data=load_dataset();torch.set_num_threads(2)
        if args.bind_existing_cache:bind_existing_caches(data,args.out,args.max_steps)
        if args.part in ['all','curvature']:run_curvature(data,args.out,args.max_steps)
        if args.part in ['all','warm']:run_warm(data,args.out)
    result=build_summary(args.out)
    print(json.dumps(dict(complete=result['complete'],out=str(args.out))),flush=True)


if __name__=='__main__':main()
