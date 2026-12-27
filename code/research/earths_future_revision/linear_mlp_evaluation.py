"""Matched four-model evaluation of an independently fitted linear correction."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from simulation.runner import design,dump
from simulation.common.data import load_dataset,BASE,ROOT
from model.common.schema import STAGES
from .linear_mlp_trial import OUT,verify_complete
from .verification import sha
from .calibration import observation_errors
from .climate import fractional_heat

FAMILIES=('T','linear_MLP','nonlinear_T','residual_MLP')
NAMES={'T':'Linear thermal','linear_MLP':'Linear + MLP','nonlinear_T':'Beta thermal','residual_MLP':'Beta + MLP'}
PROTOCOLS=('random','spatial','temporal_2011')
EVIDENCE=ROOT/'data/simulation_results/earths_future_revision_20261101'
SEED=20261113


def observation_scores(labels,schedules,ids):
    return observation_errors(labels,schedules,ids)


def align_predictions(old,new):
    keys=['protocol','label_id']
    if old.duplicated(keys).any() or new.duplicated(keys).any():
        raise ValueError('duplicate observation identity')
    joined=old.merge(new,on=keys,how='left',validate='one_to_one',suffixes=('','_new'),indicator=True)
    if not joined._merge.eq('both').all() or not np.array_equal(joined.u,joined.u_new):
        raise ValueError('New/frozen observation identity mismatch')
    return joined.drop(columns=['_merge','u_new'])


def _derived(means):
    values={('mae_days',f):means[...,i] for i,f in enumerate(FAMILIES)}
    values.update({('bias_days',f):means[...,i+4] for i,f in enumerate(FAMILIES)})
    lg,bg=means[...,0]-means[...,1],means[...,2]-means[...,3]
    with np.errstate(divide='ignore',invalid='ignore'):
        lp=np.where(means[...,0]>0,100*lg/means[...,0],np.nan)
        bp=np.where(means[...,2]>0,100*bg/means[...,2],np.nan)
    values.update({('gain_days','linear'):lg,('gain_days','beta'):bg,
        ('gain_interaction_days','linear_minus_beta'):lg-bg,
        ('gain_percent','linear'):lp,('gain_percent','beta'):bp,
        ('gain_interaction_pp','linear_minus_beta'):lp-bp,
        ('corrected_MAE_difference_days','linear_MLP_minus_beta_MLP'):means[...,1]-means[...,3]})
    return values


def paired_summary(frame,errors,*,replicates=4000,seed=SEED,primary_family_size=None):
    errors=np.asarray(errors,float)
    if errors.shape!=(len(frame),4) or not len(frame) or not np.isfinite(errors).all():
        raise ValueError('Aligned common-finite four-model errors required')
    values=np.column_stack([abs(errors),errors]);code,cells=pd.factorize(frame.weather_cell,sort=True)
    count=np.bincount(code).astype(float);sums=np.zeros((len(cells),8));np.add.at(sums,code,values)
    point=_derived(sums.sum(0)/count.sum());rng=np.random.default_rng(seed);draws=[]
    for start in range(0,replicates,100):
        frequency=rng.multinomial(len(cells),np.full(len(cells),1/len(cells)),size=min(100,replicates-start)).astype(float)
        draws.append((frequency@sums)/(frequency@count)[:,None])
    boots=_derived(np.concatenate(draws)) if draws else None
    rows=[]
    for (metric,family),value in point.items():
        low,high=np.quantile(boots[(metric,family)],[.025,.975]) if boots else [np.nan,np.nan]
        # Predeclared primary interaction in three protocols; Bonferroni family.
        slo,shi=(np.quantile(boots[(metric,family)],[.05/(2*primary_family_size),1-.05/(2*primary_family_size)])
            if boots and primary_family_size and metric=='gain_interaction_days' else [np.nan,np.nan])
        rows.append(dict(metric=metric,family=family,value=float(value),low=float(low),high=float(high),
            simultaneous_low=float(slo),simultaneous_high=float(shi),
            simultaneous_family_size=primary_family_size,observations=len(frame),weather_cells=len(cells),
            bootstrap_draws=replicates,estimand='equal_record',inference='conditional on fitted models'))
    return pd.DataFrame(rows)


def _save(folder,name,table):
    path=folder/(name+('.csv.gz' if len(table)>40000 else '.csv'))
    table.to_csv(path,index=False,compression={'method':'gzip','mtime':0} if path.suffix=='.gz' else None)
    return path


def load_records(data,out):
    old=pd.read_csv(EVIDENCE/'three_model_revision/historical/day_predictions.csv.gz')
    old=old[old.protocol.isin(PROTOCOLS)].copy();fresh=[];schedules={};inputs=[]
    for case in design():
        folder=Path(out)/'fits'/case.name
        receipt=json.loads((folder/'complete.json').read_text())
        verify_complete(folder,receipt['signature']);inputs.extend([folder/'complete.json',folder/'stage_schedules.npz'])
        with np.load(folder/'stage_schedules.npz') as z:
            ids=z['u'];pred=z['linear_MLP'];np.testing.assert_array_equal(z['stage_order'],np.array(STAGES))
        labels=data.labels[data.labels.u.isin(ids)]
        q=labels[['label_id','u']].copy();q['protocol']=case.protocol+(f'_{case.cutoff}' if case.protocol=='temporal' else '')
        q['linear_MLP_error_days']=observation_scores(labels,pred,ids)
        fresh.append(q);schedules[case.name]=(ids,pred)
    records=align_predictions(old,pd.concat(fresh,ignore_index=True))
    cols=[f+'_error_days' for f in FAMILIES]
    records['common_four']=np.isfinite(records[cols]).all(axis=1)
    return records,schedules,inputs


def historical_windows(data,schedules,out,replicates):
    """Equal-location regional means and recorded-window accuracy on identical four-model windows."""
    tables={};new=[]
    for case in design():
        if case.protocol not in ['spatial','temporal']:continue
        ids,pred=schedules[case.name]
        protocol=case.protocol+(f'_{case.cutoff}' if case.protocol=='temporal' else '')
        q=data.units.iloc[ids][['u','source','weather_cell','en_zone','latitude','longitude','year','country']].copy()
        q['protocol']=protocol;q['start_d']=pred[:,STAGES.index('R1')];q['end_d']=pred[:,STAGES.index('R3')]
        q['duration_d']=q.end_d-q.start_d
        heat=fractional_heat(data.raw[ids,:,1],q.start_d,q.end_d)
        for j,t in enumerate([25,30,35]):q[f'hot_{t}_d']=heat[:,j]
        q['family']='linear_MLP';new.append(q)
    new=pd.concat(new,ignore_index=True)
    old=pd.read_csv(EVIDENCE/'three_model_revision/historical/unit_exposures.csv.gz')
    spatial_new=new[new.protocol.eq('spatial')].copy()
    identity=pd.Index(spatial_new.u)
    if identity.has_duplicates:raise ValueError('Duplicate spatial unit prediction')
    old=old.copy();old['protocol']='spatial'
    # Independently replay source-model hot30 integrals from the same daily weather.
    replay_max=0.
    for family in ['T','nonlinear_T','residual_MLP']:
        q=old[old.family.eq(family)]
        actual=fractional_heat(data.raw[q.u.to_numpy(int),:,1],q.start_d,q.end_d)[:,1]
        np.testing.assert_allclose(actual,q.hot_30_d,atol=2e-5,rtol=0,equal_nan=True)
        replay_max=max(replay_max,float(np.nanmax(abs(actual-q.hot_30_d),initial=0)))
    matched=set(old.u.unique())&set(spatial_new.loc[np.isfinite(spatial_new.hot_30_d),'u'])
    combined=pd.concat([old[old.u.isin(matched)],spatial_new[spatial_new.u.isin(matched)]],ignore_index=True)
    if not combined.groupby('u').family.nunique().eq(4).all():raise ValueError('Incomplete four-model historical window')
    combined['location_id']=[f'{s}:{lat:.6f}:{lon:.6f}' for s,lat,lon in combined[['source','latitude','longitude']].itertuples(index=False,name=None)]
    cols=['start_d','duration_d','hot_25_d','hot_30_d','hot_35_d']
    # Frozen historical source only has hot25/35 if originally exported; preserve available columns.
    cols=[c for c in cols if combined[c].notna().all()]
    local=combined.groupby(['location_id','source','weather_cell','en_zone','latitude','longitude','family'],sort=True)[cols].mean().reset_index()
    regional=local.groupby(['en_zone','family'],sort=True)[cols].mean().reset_index()
    allmean=local.groupby('family')[cols].mean().reset_index();allmean['en_zone']='all'
    regional=pd.concat([regional,allmean],ignore_index=True)
    tables.update(historical_unit_windows=combined,historical_location_means=local,historical_regional_means=regional)
    # Reuse recorded endpoints/eligibility, then integrate the new schedule under identical weather.
    observed=pd.read_csv(EVIDENCE/'three_model_revision/historical/native_exposure_records.csv.gz')
    score_rows=[];support=[];record_rows=[]
    for protocol,q in observed.groupby('protocol',sort=True):
        p=new[new.protocol.eq(protocol)].set_index('u')
        a=q.merge(p[['start_d','end_d']],left_on='u',right_index=True,how='left',validate='many_to_one')
        a['linear_MLP_start']=a.start_d;a['linear_MLP_end']=a.end_d
        exposure=fractional_heat(data.raw[a.u.to_numpy(int),:,1],a.start_d,a.end_d)
        ti=np.array([25,30,35]);idx=pd.Index(ti).get_indexer(a.threshold_c)
        if (idx<0).any():raise ValueError('Unexpected exposure threshold')
        a['linear_MLP_exposure_days']=exposure[np.arange(len(a)),idx]
        a['linear_MLP_exposure_error_days']=a.linear_MLP_exposure_days-a.observed_exposure_days
        for threshold,b in a.groupby('threshold_c'):
            window_good=np.ones(len(b),bool)
            for family in FAMILIES:
                v=b[[family+'_start',family+'_end',family+'_exposure_error_days']].to_numpy(float)
                window_good&=np.isfinite(v).all(1)&(v[:,1]>v[:,0])&(v[:,0]>=0)
            b=b.copy();b['common_four']=window_good
            support.append(dict(protocol=protocol,threshold_c=threshold,eligible_sequences=len(b),common_sequences=int(window_good.sum())))
            b=b[b.common_four].copy()
            b['location_id']=[f'{s}:{lat:.6f}:{lon:.6f}' for s,lat,lon in b[['source','latitude','longitude']].itertuples(index=False,name=None)] if 'latitude' in b else b.u.map(data.units.set_index('u').apply(lambda r:f'{r.source}:{r.latitude:.6f}:{r.longitude:.6f}',axis=1))
            for metric in ['flowering','duration','exposure']:
                errors=[]
                for family in FAMILIES:
                    if metric=='flowering':e=b[family+'_start']-b.observed_start
                    elif metric=='duration':e=b[family+'_end']-b[family+'_start']-(b.observed_end-b.observed_start)
                    else:e=b[family+'_exposure_error_days']
                    errors.append(e.to_numpy())
                # Mean absolute sequence error within location; paired differences retain signs.
                err=pd.DataFrame(abs(np.column_stack(errors)),columns=FAMILIES)
                err['location_id']=b.location_id.to_numpy();err['weather_cell']=b.weather_cell.to_numpy()
                loc=err.groupby(['location_id','weather_cell'])[list(FAMILIES)].mean().reset_index()
                estimates=paired_summary(loc,loc[list(FAMILIES)].to_numpy(),replicates=replicates)
                estimates=estimates[~estimates.metric.eq('bias_days')].copy()
                estimates['protocol']=protocol;estimates['threshold_c']=threshold;estimates['outcome']=metric
                estimates['estimand']='equal_location_mean_absolute_sequence_error'
                score_rows.append(estimates)
            record_rows.append(b)
    tables['recorded_window_scores']=pd.concat(score_rows,ignore_index=True)
    tables['recorded_window_support']=pd.DataFrame(support)
    tables['recorded_window_predictions']=pd.concat(record_rows,ignore_index=True)
    return tables,dict(historical_common_sequences=len(matched),historical_common_locations=local.location_id.nunique(),
        original_hot30_replay_max_abs_d=replay_max)


def prepare(out=OUT,*,replicates=4000):
    out=Path(out);folder=out/'analysis';folder.mkdir(exist_ok=True)
    data=load_dataset();records,schedules,inputs=load_records(data,out)
    allstats=[];subgroups=[];support=[]
    error_cols=[f+'_error_days' for f in FAMILIES]
    for protocol,q in records.groupby('protocol',sort=True):
        common=q[q.common_four]
        estimates=paired_summary(common,common[error_cols],replicates=replicates,primary_family_size=3);estimates['protocol']=protocol
        allstats.append(estimates)
        row=dict(protocol=protocol,eligible_records=len(q),common_three=int(q.common_finite.sum()),common_four=len(common))
        for f in FAMILIES:row[f+'_available']=int(q[f+'_error_days'].notna().sum())
        support.append(row)
        for source,g in common.groupby('source'):
            s=paired_summary(g,g[error_cols],replicates=replicates);s['protocol']=protocol;s['source']=source;subgroups.append(s)
    overall=pd.concat(allstats,ignore_index=True)
    tables=dict(overall_scores=overall,source_scores=pd.concat(subgroups,ignore_index=True),
        common_support=pd.DataFrame(support),day_predictions=records)
    stage_rows=[]
    for (protocol,stage),q in records[records.common_four].groupby(['protocol','stage']):
        for f in FAMILIES:
            e=q[f+'_error_days'].to_numpy()
            stage_rows.append(dict(protocol=protocol,stage=stage,family=f,mae_days=float(np.mean(abs(e))),bias_days=float(np.mean(e)),observations=len(q)))
    tables['stage_scores']=pd.DataFrame(stage_rows)
    windows,window_summary=historical_windows(data,schedules,out,replicates);tables.update(windows)
    files={k:_save(folder,k,v) for k,v in tables.items()}
    summary=dict(complete=True,families=list(FAMILIES),names=NAMES,protocols=list(PROTOCOLS),
        completed_cases=len(schedules),bootstrap_draws=replicates,bootstrap_unit='whole weather cell',
        primary_interaction='(MAE_linear−MAE_linear_MLP)−(MAE_beta−MAE_beta_MLP)',
        primary_interaction_interval='Pointwise95% plus Bonferroni98.333% intervals for the three declared protocols',
        inference_conditions='Fixed fitted models and retained observation composition; training-seed variability not quantified',
        scores=json.loads(overall.to_json(orient='records')),common_support=tables['common_support'].to_dict('records'),
        **window_summary,active_manuscript_changed=False)
    dump(folder/'summary.json',summary)
    source=[*inputs,EVIDENCE/'three_model_revision/historical/day_predictions.csv.gz',
        EVIDENCE/'three_model_revision/historical/unit_exposures.csv.gz',
        EVIDENCE/'three_model_revision/historical/native_exposure_records.csv.gz',Path(__file__)]
    proof=dict(complete=True,source_sha256={str(p):sha(p) for p in source},
        output_sha256={p.name:sha(p) for p in [*files.values(),folder/'summary.json']},
        tables={k:p.name for k,p in files.items()},original_inputs_unchanged=True)
    dump(folder/'verification.json',proof)
    return tables,summary


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=OUT);p.add_argument('--replicates',type=int,default=4000)
    a=p.parse_args();_,summary=prepare(a.out,replicates=a.replicates)
    print(json.dumps({k:v for k,v in summary.items() if k!='scores'},indent=2))
