"""Frozen two-model numerical evidence, replayed from full held-out schedules.

The original fits and observation tables are read-only. Every comparison is
paired on the selected two models, with source-native observation operators.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from data_paths import dataset_file
from model.common.schema import STAGES
from simulation.common.data import BASE, load_dataset
from simulation.runner import design, dump
from .calibration import observation_errors
from .observations import native_windows
from .verification import sha
from .two_model_config import EVIDENCE, FAMILIES, HIST, NAMES, TRIAL, ZONES

SEED = 20261113
THRESHOLDS = (25, 30, 35)
LOCATION_KEYS = ['location_id', 'source', 'weather_cell', 'en_zone', 'latitude', 'longitude']


def observation_scores(labels, schedules, ids):
    return observation_errors(labels, schedules, ids)


def align_schedules(ids, original, new_ids, corrected):
    """Align exactly the same held-out sequence identities without row assumptions."""
    ids, new_ids = np.asarray(ids), np.asarray(new_ids)
    if pd.Index(ids).has_duplicates or pd.Index(new_ids).has_duplicates:
        raise ValueError('Duplicate schedule identity')
    at = pd.Index(new_ids).get_indexer(ids)
    if len(ids) != len(new_ids) or (at < 0).any():
        raise ValueError('Frozen/new schedule identity mismatch')
    if len(original) != len(ids) or len(corrected) != len(new_ids):
        raise ValueError('Schedule identity dimensions differ')
    return np.asarray(original, float), np.asarray(corrected, float)[at]


def heat_exposure(tmax, start, end, lengths, *, thresholds=THRESHOLDS):
    """Fractional-day counts on actual weather horizons; invalid rows stay NaN."""
    tmax, start, end, lengths = [np.asarray(v, float) for v in (tmax, start, end, lengths)]
    if tmax.ndim != 2 or any(v.shape != (len(tmax),) for v in [start, end, lengths]):
        raise ValueError('Aligned daily weather and window boundaries required')
    day = np.arange(tmax.shape[1])[None, :]
    valid_weather = np.all(np.isfinite(tmax) | (day >= lengths[:, None]), axis=1)
    valid = (np.isfinite(start) & np.isfinite(end) & np.isfinite(lengths) & (start >= 0)
             & (end > start) & (end <= lengths) & (lengths <= tmax.shape[1]) & valid_weather)
    result = np.full((len(tmax), len(thresholds)), np.nan)
    for begin in range(0, len(tmax), 5000):
        rows = np.flatnonzero(valid[begin:begin+5000]) + begin
        overlap = np.maximum(0., np.minimum(day+1, end[rows, None])-np.maximum(day, start[rows, None]))
        for j, threshold in enumerate(thresholds):
            result[rows, j] = (overlap * (tmax[rows] >= threshold)).sum(axis=1)
    return result


def error_gain_attribution(tmax, s0, e0, s1, e1, observed, lengths, *, threshold=30):
    """Symmetric signed attribution of error reduction; all four windows required."""
    s0, e0, s1, e1, observed = [np.asarray(v, float) for v in (s0, e0, s1, e1, observed)]
    d0, d1 = e0-s0, e1-s1
    exposure = np.column_stack([heat_exposure(tmax, s, s+d, lengths, thresholds=[threshold])[:, 0]
        for s, d in [(s0,d0),(s1,d0),(s0,d1),(s1,d1)]])
    eligible = np.isfinite(exposure).all(1) & np.isfinite(observed)
    loss = abs(exposure-observed[:, None]); loss[~eligible] = np.nan
    timing = .5*((loss[:,0]-loss[:,1])+(loss[:,2]-loss[:,3]))
    duration = .5*((loss[:,0]-loss[:,2])+(loss[:,1]-loss[:,3]))
    total = loss[:,0]-loss[:,3]
    np.testing.assert_allclose(timing+duration, total, atol=1e-12, rtol=0, equal_nan=True)
    return pd.DataFrame(dict(eligible=eligible,timing=timing,duration=duration,total=total,
        duration_minus_timing=duration-timing, exposure_00=exposure[:,0],exposure_10=exposure[:,1],
        exposure_01=exposure[:,2],exposure_11=exposure[:,3]))


def _locations(frame):
    frame = frame.copy()
    frame['location_id'] = [f'{s}:{lat:.6f}:{lon:.6f}' for s,lat,lon in
        frame[['source','latitude','longitude']].itertuples(index=False,name=None)]
    return frame


def location_means(frame, columns):
    """Average sequences within each original observation location."""
    frame = _locations(frame) if 'location_id' not in frame else frame
    keys = [c for c in LOCATION_KEYS if c in frame]
    values = frame.groupby(keys,sort=True,dropna=False)[columns].mean().reset_index()
    values['nseq'] = frame.groupby(keys,sort=True,dropna=False).size().to_numpy()
    return values


def _cluster_means(frame, values, *, replicates, seed, weights=None, cluster='weather_cell'):
    values = np.asarray(values, float)
    if values.ndim == 1: values = values[:,None]
    if not len(frame) or len(frame) != len(values) or not np.isfinite(values).all():
        raise ValueError('Aligned common-finite two-model values required')
    if not isinstance(replicates,int) or replicates < 0:
        raise ValueError('Nonnegative integer bootstrap count required')
    weights = np.ones(len(frame)) if weights is None else np.asarray(weights,float)
    if weights.shape != (len(frame),) or (weights <= 0).any() or not np.isfinite(weights).all():
        raise ValueError('Finite positive evaluation weights required')
    code, cells = pd.factorize(frame[cluster],sort=True)
    sums = np.zeros((len(cells),values.shape[1])); counts = np.bincount(code,weights=weights)
    np.add.at(sums,code,values*weights[:,None])
    point = sums.sum(0)/counts.sum(); boots = []
    rng = np.random.default_rng(seed)
    for begin in range(0,replicates,100):
        frequencies = rng.multinomial(len(cells),np.full(len(cells),1/len(cells)),
            size=min(100,replicates-begin)).astype(float)
        boots.append((frequencies@sums)/(frequencies@counts)[:,None])
    return point, np.concatenate(boots) if boots else np.empty((0,values.shape[1])), len(cells)


def _interval(values, alpha=.05):
    if not len(values): return np.nan,np.nan
    finite = np.asarray(values)[np.isfinite(values)]
    return tuple(np.quantile(finite,[alpha/2,1-alpha/2])) if len(finite) else (np.nan,np.nan)


def paired_summary(frame, errors, *, replicates=4000, seed=SEED, family_size=None, weights=None, cluster='weather_cell'):
    """Shared whole-cell inference for both models and their paired improvement."""
    errors = np.asarray(errors,float)
    if errors.shape != (len(frame),2) or not np.isfinite(errors).all():
        raise ValueError('Aligned common-finite two-model errors required')
    point, boots, cells = _cluster_means(frame,np.c_[abs(errors),errors],
        replicates=replicates,seed=seed,weights=weights,cluster=cluster)
    support = dict(sequences=int(frame.nseq.sum()) if 'nseq' in frame else (frame.u.nunique() if 'u' in frame else len(frame)),
        observations=len(frame),locations=frame.location_id.nunique() if 'location_id' in frame else np.nan,
        weather_cells=frame.weather_cell.nunique(),resampling_clusters=cells,bootstrap_draws=replicates,inference='conditional on fitted models')
    scores=[]
    for i, metric in enumerate(['mae_days','bias_days']):
        for j,family in enumerate(FAMILIES):
            low,high = _interval(boots[:,i*2+j]);scores.append(dict(metric=metric,family=family,
                value=point[i*2+j],low=low,high=high,**support))
    gains=[]
    gain, b_gain = point[0]-point[1],boots[:,0]-boots[:,1]
    with np.errstate(invalid='ignore',divide='ignore'):
        percentage = 100*gain/point[0] if point[0]>0 else np.nan
        b_pct = np.where(boots[:,0]>0,100*b_gain/boots[:,0],np.nan)
    for metric,value,draws in [('gain_days',gain,b_gain),('gain_percent',percentage,b_pct)]:
        low,high = _interval(draws)
        slo,shi = _interval(draws,.05/family_size) if family_size else (np.nan,np.nan)
        gains.append(dict(metric=metric,family='linear_MLP',baseline='T',value=value,low=low,high=high,
            simultaneous_low=slo,simultaneous_high=shi,family_size=family_size,**support))
    return pd.DataFrame(scores),pd.DataFrame(gains)


def evaluation_weights(frame, policy):
    """Fixed observation-population weights for prespecified robustness estimands."""
    if policy in ['equal_record','equal_location']:return np.ones(len(frame))
    key={'equal_zone':'en_zone'}.get(policy)
    if key is None:raise ValueError('Unknown evaluation policy')
    return (1/frame.groupby(key)[key].transform('size')).to_numpy()


def _sources():
    from simulation.common.shared_data import table_paths
    from simulation.common.weather_store import store_path
    paths = [Path(__file__),Path(__file__).with_name('two_model_config.py')]
    for name in ['manifest.json','units.csv.gz','labels.csv.gz','native_inputs.npz']:
        p = dataset_file(BASE,name)
        if Path(p).exists(): paths.append(Path(p))
    for p in table_paths().values():
        p=Path(p)
        if p.is_file():paths.append(p)
    weather = store_path('historical')
    if weather.is_file():paths.append(weather)
    for name in ['calibration.py','observations.py','verification.py']:
        paths.append(Path(__file__).with_name(name))
    from .two_model_config import ROOT
    for name in ['data_paths.py','simulation/common/data.py','simulation/common/shared_data.py',
                 'simulation/common/weather_store.py','simulation/common/metrics.py',
                 'simulation/common/io.py','simulation/runner.py','model/common/schema.py']:
        paths.append(ROOT/name)
    for case in design():
        for base in [BASE,TRIAL]:
            for name in ['stage_schedules.npz','complete.json','fit_receipt.json','memberships.csv.gz']:
                p=base/'fits'/case.name/name
                if p.exists():paths.append(p)
    return sorted(set(paths))


def verify_schedule_receipt(folder):
    """Require unchanged frozen prediction bytes before any numerical replay."""
    folder=Path(folder);receipt=json.loads((folder/'complete.json').read_text())
    path=folder/'stage_schedules.npz'
    if not receipt.get('complete') or receipt.get('files',{}).get(path.name)!=sha(path):
        raise ValueError('Frozen stage schedule differs from completed fit receipt')
    return receipt


def _read_schedules(data):
    records=[]; windows=[]
    unit_cols=['u','unit','source','weather_cell','en_zone','latitude','longitude','year','country','x_m','y_m']
    for case in design():
        protocol = case.protocol+(f'_{case.cutoff}' if case.protocol=='temporal' else '')
        verify_schedule_receipt(BASE/'fits'/case.name)
        receipt=verify_schedule_receipt(TRIAL/'fits'/case.name)
        if not receipt.get('source_isolation_passed') or not receipt.get('base_weights_frozen'):
            raise ValueError('Linear correction lacks verified source isolation and frozen base')
        with np.load(BASE/'fits'/case.name/'stage_schedules.npz') as z:
            ids, original = z['u'],z['T']
            np.testing.assert_array_equal(z['stage_order'],np.array(STAGES))
        with np.load(TRIAL/'fits'/case.name/'stage_schedules.npz') as z:
            linear,mlp=align_schedules(ids,original,z['u'],z['linear_MLP'])
            np.testing.assert_array_equal(z['stage_order'],np.array(STAGES))
        labels = data.labels[data.labels.u.isin(ids)]
        q = labels[['label_id','u','stage','stage_index','elapsed_days','observation_role','monotonic_adjusted']].copy()
        q = q.merge(data.units[unit_cols],on='u',how='left',validate='many_to_one')
        q['protocol'],q['case'] = protocol,case.name
        for family,prediction in zip(FAMILIES,[linear,mlp]):
            q[family+'_error_days'] = observation_scores(labels,prediction,ids)
        q['common_two'] = np.isfinite(q[[f+'_error_days' for f in FAMILIES]]).all(axis=1)
        records.append(_locations(q))
        if case.protocol not in ['spatial','temporal']:continue
        q=data.units.iloc[ids][unit_cols].copy();q['protocol'],q['case']=protocol,case.name
        for family,prediction in zip(FAMILIES,[linear,mlp]):
            q[family+'_start']=prediction[:,STAGES.index('R1')]
            q[family+'_end']=prediction[:,STAGES.index('R3')]
        windows.append(_locations(q))
    records=pd.concat(records,ignore_index=True)
    if records.duplicated(['protocol','label_id']).any():raise ValueError('Duplicate held-out label identity')
    windows=pd.concat(windows,ignore_index=True)
    if windows.duplicated(['protocol','u']).any():raise ValueError('Duplicate held-out window identity')
    return records,windows


def _phenology(records,replicates,seed):
    scores=[];gains=[];support=[];stages=[]
    cols=[f+'_error_days' for f in FAMILIES]
    for protocol,allq in records.groupby('protocol',sort=True):
        q=allq[allq.common_two]
        s,g=paired_summary(q,q[cols],replicates=replicates,seed=seed)
        scores.append(s.assign(protocol=protocol,estimand='equal_record'));gains.append(g.assign(protocol=protocol,estimand='equal_record'))
        support.append(dict(protocol=protocol,eligible_records=len(allq),common_two=len(q),
            **{f+'_available':int(allq[f+'_error_days'].notna().sum()) for f in FAMILIES}))
        for stage,b in q.groupby('stage'):
            for family in FAMILIES:
                e=b[family+'_error_days'].to_numpy()
                stages.append(dict(protocol=protocol,stage=stage,family=family,mae_days=abs(e).mean(),bias_days=e.mean(),observations=len(b)))
    return dict(day_predictions=records,phenology_scores=pd.concat(scores),phenology_gains=pd.concat(gains),
        phenology_support=pd.DataFrame(support),stage_scores=pd.DataFrame(stages))


def _historical(data,windows):
    q=windows[windows.protocol.eq('spatial')].copy();ids=q.u.to_numpy(int)
    rows=[];availability=[]
    common=np.ones(len(q),bool)
    for family in FAMILIES:
        heat=heat_exposure(data.raw[ids,:,1],q[family+'_start'],q[family+'_end'],data.lengths[ids])
        good=np.isfinite(heat).all(1);common&=good
        a=q.copy();a['family']=family;a['start_d']=a[family+'_start'];a['end_d']=a[family+'_end'];a['duration_d']=a.end_d-a.start_d
        for j,t in enumerate(THRESHOLDS):a[f'hot_{t}_d']=heat[:,j]
        a['available']=good;rows.append(a)
        availability.append(dict(family=family,eligible_sequences=len(q),available_sequences=int(good.sum())))
    combined=pd.concat([a[common] for a in rows],ignore_index=True)
    combined=combined.drop(columns=[f+'_'+c for f in FAMILIES for c in ['start','end']]+['available'])
    columns=['start_d','end_d','duration_d',*[f'hot_{t}_d' for t in THRESHOLDS]]
    local=[]
    for family,a in combined.groupby('family'):
        local.append(location_means(a,columns).assign(family=family))
    local=pd.concat(local,ignore_index=True)
    regional=[]
    for family,a in local.groupby('family'):
        for zone,b in [('all',a),*list(a.groupby('en_zone'))]:
            regional.append(dict(family=family,en_zone=zone,locations=len(b),sequences=int(b.nseq.sum()),
                **b[columns].mean().to_dict()))
    return dict(historical_unit_windows=combined,historical_location_means=local,
        historical_regional_means=pd.DataFrame(regional),historical_support=pd.DataFrame(availability))


def _recorded(data,windows):
    observed=native_windows(data.labels).reset_index()
    q=windows.merge(observed,on='u',how='inner',validate='many_to_one')
    support=[];parts=[]
    for protocol,allq in q.groupby('protocol',sort=True):
        ids=allq.u.to_numpy(int);weather=data.raw[ids,:,1];lengths=data.lengths[ids]
        observed_heat=heat_exposure(weather,allq.observed_start,allq.observed_end,lengths)
        predicted={f:heat_exposure(weather,allq[f+'_start'],allq[f+'_end'],lengths) for f in FAMILIES}
        common=np.isfinite(observed_heat).all(1)
        available={f:np.isfinite(v).all(1) for f,v in predicted.items()}
        for good in available.values():common&=good
        for j,t in enumerate(THRESHOLDS):
            support.append(dict(protocol=protocol,threshold_c=t,eligible_sequences=len(allq),
                observed_available=int(np.isfinite(observed_heat).all(1).sum()),common_sequences=int(common.sum()),
                locations=allq.loc[common,'location_id'].nunique(),weather_cells=allq.loc[common,'weather_cell'].nunique(),
                **{f+'_available':int(v.sum()) for f,v in available.items()}))
            a=allq.loc[common].copy();a['threshold_c']=t;a['observed_exposure_days']=observed_heat[common,j]
            for f in FAMILIES:
                a[f+'_exposure_days']=predicted[f][common,j]
                a[f+'_exposure_error_days']=a[f+'_exposure_days']-a.observed_exposure_days
                a[f+'_flowering_error_days']=a[f+'_start']-a.observed_start
                a[f+'_milk_error_days']=a[f+'_end']-a.observed_end
                a[f+'_duration_error_days']=(a[f+'_end']-a[f+'_start'])-(a.observed_end-a.observed_start)
            parts.append(a)
    return pd.concat(parts,ignore_index=True),pd.DataFrame(support)


def _exposure_stats(records,replicates,seed):
    scores=[];gains=[];locations=[];regional=[];robustness=[];blocks=[]
    for (protocol,threshold),q in records.groupby(['protocol','threshold_c'],sort=True):
        for outcome in ['exposure','flowering','milk','duration']:
            errors=q[[f+'_'+outcome+'_error_days' for f in FAMILIES]].to_numpy()
            err=q[LOCATION_KEYS+['x_m','y_m']].copy();err['linear_mae'],err['mlp_mae']=abs(errors).T
            local=location_means(err,['linear_mae','mlp_mae','x_m','y_m'])
            local['gain']=local.linear_mae-local.mlp_mae
            local=local.assign(protocol=protocol,threshold_c=threshold,outcome=outcome)
            locations.append(local)
            family_size=2 if threshold==30 and outcome=='exposure' else None
            s,g=paired_summary(local,local[['linear_mae','mlp_mae']],replicates=replicates,seed=seed,family_size=family_size)
            s=s[s.metric.eq('mae_days')]
            scores.append(s.assign(protocol=protocol,threshold_c=threshold,outcome=outcome,estimand='equal_location'))
            gains.append(g.assign(protocol=protocol,threshold_c=threshold,outcome=outcome,estimand='equal_location'))
            if outcome!='exposure':continue
            for zone in ZONES:
                b=local[local.en_zone.eq(zone)]
                if not len(b):
                    for metric in ['gain_days','gain_percent']:
                        regional.append(pd.DataFrame([dict(protocol=protocol,threshold_c=threshold,en_zone=zone,metric=metric,
                            family='linear_MLP',value=np.nan,low=np.nan,high=np.nan,simultaneous_low=np.nan,
                            simultaneous_high=np.nan,family_size=10,sequences=0,locations=0,weather_cells=0,descriptive=True)]))
                    continue
                _,g=paired_summary(b,b[['linear_mae','mlp_mae']],replicates=replicates,seed=seed,
                    family_size=10 if threshold==30 else None)
                descriptive=b.weather_cell.nunique()<30 or b.nseq.sum()<100
                regional.append(g.assign(protocol=protocol,threshold_c=threshold,en_zone=zone,descriptive=descriptive))
            for policy in ['equal_record','equal_location','equal_zone']:
                if policy=='equal_record':
                    frame=q;values=q[[f+'_exposure_error_days' for f in FAMILIES]];weights=None
                else:
                    frame=local;values=local[['linear_mae','mlp_mae']]
                    weights=evaluation_weights(local,policy)
                _,g=paired_summary(frame,values,replicates=replicates,seed=seed,weights=weights)
                robustness.append(g.assign(protocol=protocol,threshold_c=threshold,source='all',policy=policy))
            if threshold==30:
                for km in [50,100]:
                    for origin in [0.,.5]:
                        b=local.copy();size=km*1000
                        b['block']=[f'{x}:{y}' for x,y in np.floor(b[['x_m','y_m']].to_numpy()/size-origin).astype(int)]
                        _,g=paired_summary(b,b[['linear_mae','mlp_mae']],replicates=replicates,seed=seed,cluster='block')
                        blocks.append(g.assign(protocol=protocol,threshold_c=threshold,block_km=km,origin_fraction=origin,
                            resampling_blocks=b.block.nunique()))
    return dict(exposure_scores=pd.concat(scores,ignore_index=True),exposure_gains=pd.concat(gains,ignore_index=True),
        location_errors=pd.concat(locations,ignore_index=True),regional_gains=pd.concat(regional,ignore_index=True),
        evaluation_weight_gains=pd.concat(robustness,ignore_index=True),block_gains=pd.concat(blocks,ignore_index=True))


def _attributions(data,records,replicates,seed):
    units=[];summary=[];support=[]
    for (protocol,threshold),q in records.groupby(['protocol','threshold_c'],sort=True):
        ids=q.u.to_numpy(int)
        a=error_gain_attribution(data.raw[ids,:,1],q.T_start,q.T_end,q.linear_MLP_start,q.linear_MLP_end,
            q.observed_exposure_days,data.lengths[ids],threshold=threshold)
        a=pd.concat([q.reset_index(drop=True),a],axis=1)
        for zone,b in [('all',a),*[(zone,a[a.en_zone.eq(zone)]) for zone in ZONES]]:
            eligible=b[b.eligible]
            support.append(dict(protocol=protocol,threshold_c=threshold,en_zone=zone,scored_sequences=len(b),
                eligible_sequences=len(eligible),excluded_sequences=len(b)-len(eligible),
                scored_locations=b.location_id.nunique(),eligible_locations=eligible.location_id.nunique()))
            if not len(eligible):continue
            cols=['timing','duration','total','duration_minus_timing']
            local=location_means(eligible,cols)
            point,boots,cells=_cluster_means(local,local[cols],replicates=replicates,seed=seed)
            for j,metric in enumerate(cols):
                lo,hi=_interval(boots[:,j]);slo,shi=_interval(boots[:,j],.05/10) if zone!='all' and threshold==30 else (np.nan,np.nan)
                summary.append(dict(protocol=protocol,threshold_c=threshold,en_zone=zone,metric=metric,value=point[j],
                    low=lo,high=hi,simultaneous_low=slo,simultaneous_high=shi,
                    sequences=len(eligible),locations=len(local),weather_cells=cells,bootstrap_draws=replicates,
                    descriptive=(cells<30 or len(eligible)<100)))
        units.append(a)
    return dict(attribution_units=pd.concat(units,ignore_index=True),attribution_summary=pd.DataFrame(summary),
        attribution_support=pd.DataFrame(support))


def _save(name,table):
    path=HIST/(name+('.csv.gz' if len(table)>40000 else '.csv'))
    temporary=path.with_name(path.name+'.tmp')
    table.to_csv(temporary,index=False,compression={'method':'gzip','mtime':0} if path.suffix=='.gz' else None)
    temporary.replace(path)
    return path


def _cached(replicates,seed):
    proof_path=HIST/'verification.json'
    if not proof_path.exists():return None
    proof=json.loads(proof_path.read_text())
    if not proof.get('complete') or proof.get('families')!=list(FAMILIES):return None
    if proof.get('bootstrap_draws')!=replicates or proof.get('seed')!=seed:return None
    for p,h in proof['source_sha256'].items():
        if not Path(p).is_file() or sha(p)!=h:return None
    for name,h in proof['output_sha256'].items():
        if not (HIST/name).is_file() or sha(HIST/name)!=h:return None
    return {key:pd.read_csv(HIST/name,low_memory=False) for key,name in proof['tables'].items()}


def prepare(*,replicates=4000,seed=SEED,force=False):
    """Reproduce evidence or return a cache after checking every input/output hash."""
    HIST.mkdir(parents=True,exist_ok=True)
    if not force:
        cached=_cached(replicates,seed)
        if cached is not None:return cached
    sources=_sources();before={str(p):sha(p) for p in sources}
    data=load_dataset();records,windows=_read_schedules(data)
    tables=_phenology(records,replicates,seed)
    tables.update(_historical(data,windows))
    recorded,support=_recorded(data,windows)
    tables.update(window_predictions=recorded,window_support=support)
    tables.update(_exposure_stats(recorded,replicates,seed))
    tables.update(_attributions(data,recorded,replicates,seed))
    files={key:_save(key,table) for key,table in tables.items()}
    summary=dict(complete=True,families=list(FAMILIES),names=NAMES,completed_cases=len(design()),
        bootstrap_draws=replicates,seed=seed,bootstrap_unit='whole weather cell; paired shared draws',
        phenology_estimand='equal retained native observation record',
        exposure_estimand='mean absolute sequence error within observation location, then equal-location mean',
        evaluation_scope='Combined observation cohort; equal-record, equal-location and equal-region sensitivities',
        primary_family='spatial and later-year heat-exposure absolute/relative paired gains at30C; two comparisons',
        primary_interval='pointwise95% and Bonferroni97.5%; conditional on fitted models',
        regional_family='10 environmental zones per protocol at30C; Bonferroni99.5%',
        sparse_definition='fewer than30 weather cells or100 recorded sequences; descriptive',
        attribution='symmetric fixed-weather exposure-error reduction; all four windows valid; no clipping/imputation',
        historical_common_sequences=tables['historical_unit_windows'].u.nunique(),
        historical_common_locations=tables['historical_location_means'].location_id.nunique(),
        phenology_support=tables['phenology_support'].to_dict('records'),
        window_support=tables['window_support'].to_dict('records'),
        attribution_support=tables['attribution_support'].to_dict('records'),
        original_inputs_unchanged=True)
    dump(HIST/'summary.json',summary)
    after={str(p):sha(p) for p in sources}
    if before!=after:raise ValueError('Read-only original input changed during evidence preparation')
    proof=dict(complete=True,families=list(FAMILIES),bootstrap_draws=replicates,seed=seed,
        source_sha256=before,output_sha256={p.name:sha(p) for p in [*files.values(),HIST/'summary.json']},
        tables={k:p.name for k,p in files.items()},original_inputs_unchanged=True)
    dump(HIST/'verification.json',proof)
    return tables


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--replicates',type=int,default=4000)
    parser.add_argument('--seed',type=int,default=SEED);parser.add_argument('--force',action='store_true')
    args=parser.parse_args();prepare(replicates=args.replicates,seed=args.seed,force=args.force)
    print((HIST/'summary.json').read_text())
