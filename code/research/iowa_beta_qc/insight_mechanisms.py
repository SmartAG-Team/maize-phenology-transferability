"""Post-fit diagnostics of observation precision and weather-day allocation.

These are exact decompositions of archived scores, not additional fitted models
or estimates of unobserved stage dates. Original forecasts remain unchanged.
"""

from simulation.common.weather_store import open_native_inputs
from data_paths import release_directory

from data_paths import dataset_file

from pathlib import Path

import argparse, json

import numpy as np

import pandas as pd

from .data import BASE, sha

from . import VERSION

from simulation.calibration import FAMILIES

from .day_metrics import clustered_estimates

from simulation.runner import dump

PROTOCOLS=('spatial','temporal_2011','temporal_2016')

def interval_effects(days,base_lower,base_upper,model_lower,model_upper):
    d,bl,bu,ml,mu=map(lambda x:np.asarray(x,float),(days,base_lower,base_upper,model_lower,model_upper))
    if not all(x.shape==d.shape for x in [bl,bu,ml,mu]) or not np.isfinite(np.c_[d,bl,bu,ml,mu]).all():
        raise ValueError('Aligned finite assessment days and interval boundaries required')
    if np.any(bu<bl) or np.any(mu<ml):raise ValueError('Reversed stage interval')
    cb,hb=(bl+bu)/2,(bu-bl)/2;cm,hm=(ml+mu)/2,(mu-ml)/2
    error=lambda c,h:np.clip(d,c-h,c+h)-d
    b,center_only,width_only,m=error(cb,hb),error(cm,hb),error(cb,hm),error(cm,hm)
    result={}
    for label,fun in [('mae',np.abs),('bias',lambda x:x)]:
        v0,vc,vw,v1=map(fun,(b,center_only,width_only,m))
        result.update({f'base_{label}':v0,f'model_{label}':v1,f'{label}_change':v1-v0,
            f'center_{label}':.5*((vc-v0)+(v1-vw)),
            f'width_{label}':.5*((vw-v0)+(v1-vc))})
        np.testing.assert_allclose(result[f'center_{label}']+result[f'width_{label}'],v1-v0,rtol=0,atol=1e-10)
    return result

def heat_allocation(tmax,start,end,observed_start,observed_end,threshold):
    weather=np.asarray(tmax,float);start,end,os,oe=map(lambda x:np.asarray(x,float),(start,end,observed_start,observed_end))
    if weather.ndim!=2 or any(x.shape!=(len(weather),) for x in [start,end,os,oe]):
        raise ValueError('Aligned weather and interval boundaries required')
    if (not np.isfinite(np.c_[start,end,os,oe]).all() or np.any(start<0) or np.any(os<0)
            or np.any(end<start) or np.any(oe<os) or np.any(end>weather.shape[1]) or np.any(oe>weather.shape[1])):
        raise ValueError('Invalid exposure interval')
    day=np.arange(weather.shape[1])[None,:]
    overlap=lambda a,b:np.maximum(0.,np.minimum(day+1,b[:,None])-np.maximum(day,a[:,None]))
    delta=overlap(start,end)-overlap(os,oe);hot=weather>=threshold
    extra=(np.maximum(delta,0)*hot).sum(1);missed=(np.maximum(-delta,0)*hot).sum(1)
    net=extra-missed;gross=extra+missed;cancelled=2*np.minimum(extra,missed)
    np.testing.assert_allclose(gross,abs(net)+cancelled,rtol=0,atol=1e-10)
    return dict(extra=extra,missed=missed,net_error=net,gross=gross,cancelled=cancelled)

def window_errors(start_error,end_error):
    ds,de=np.asarray(start_error,float),np.asarray(end_error,float)
    shift=(ds+de)/2;duration=de-ds;mae=(abs(ds)+abs(de))/2
    np.testing.assert_allclose(mae,np.maximum(abs(shift),abs(duration)/2),rtol=0,atol=1e-10)
    return dict(shift=shift,duration=duration,boundary_mae=mae)

def window_effects(base_position,base_duration,model_position,model_duration):
    cb,db,cm,dm=map(lambda a:np.asarray(a,float),(base_position,base_duration,model_position,model_duration))
    f=lambda c,d:np.maximum(abs(c),abs(d)/2)
    b,c,d,m=f(cb,db),f(cm,db),f(cb,dm),f(cm,dm)
    position=.5*((c-b)+(m-d));duration=.5*((d-b)+(m-c))
    np.testing.assert_allclose(position+duration,m-b,rtol=0,atol=1e-10)
    return dict(base_mae=b,model_mae=m,mae_change=m-b,
        position_contribution=position,duration_contribution=duration)

def interval_records(base):
    p=base/'analysis/day_predictions.csv.gz'
    fields=['label_id','protocol','case','u','unit','source','weather_cell','en_zone','stage','stage_index','elapsed_days','common_finite']
    raw=pd.read_csv(p,usecols=fields,low_memory=False)
    raw=raw[raw.protocol.isin(PROTOCOLS)&raw.source.eq('C2D2')&raw.common_finite&raw.stage_index.lt(16)].copy()
    parts=[];inputs={str(p):sha(p)}
    for case,q in raw.groupby('case',sort=True):
        path=base/'fits'/case/'stage_schedules.npz';inputs[str(path)]=sha(path)
        with np.load(path) as archive:
            at=pd.Index(archive['u']).get_indexer(q.u);assert (at>=0).all()
            stage=q.stage_index.to_numpy(int)
            bounds={family:(archive[family][at,stage].astype(float),archive[family][at,stage+1].astype(float)) for family in FAMILIES}
        finite=np.isfinite(np.column_stack([x for pair in bounds.values() for x in pair])).all(1)
        q=q[finite].copy();days=q.elapsed_days.to_numpy(float)
        bl,bu=(a[finite] for a in bounds['nonlinear_T'])
        for family in [f for f in FAMILIES if f!='nonlinear_T']:
            ml,mu=(a[finite] for a in bounds[family]);part=q.copy();part['family']=family
            part['beta_lower'],part['beta_upper'],part['model_lower'],part['model_upper']=bl,bu,ml,mu
            for key,value in interval_effects(days,bl,bu,ml,mu).items():part[key]=value
            parts.append(part)
    return pd.concat(parts,ignore_index=True),inputs

def interval_scores(records,replicates):
    rows=[];metrics=['base_mae','model_mae','mae_change','center_mae','width_mae','base_bias','model_bias','bias_change','center_bias','width_bias']
    for (protocol,family),q in records.groupby(['protocol','family'],sort=True):
        groups=[('overall','all',q),*[( 'stage',k,g) for k,g in q.groupby('stage')],
            *[('en_zone',k,g) for k,g in q.groupby('en_zone')]]
        for dimension,stratum,g in groups:
            draws=replicates if dimension=='overall' else min(1000,replicates)
            estimates=clustered_estimates(g,g[metrics].to_numpy(float),draws)
            rows.extend(dict(protocol=protocol,family=family,dimension=dimension,stratum=stratum,
                metric=metric,unit='days',**value) for metric,value in zip(metrics,estimates))
    return pd.DataFrame(rows)

def exposure_records(base):
    path=base/'analysis/exposure_predictions.csv.gz';raw=pd.read_csv(path,low_memory=False)
    raw=raw[raw.common_finite].copy();native=(dataset_file(base, 'native_inputs.npz'))
    with open_native_inputs(native) as a:tmax=a['raw'][:,:,1]
    parts=[]
    for protocol,q in raw.groupby('protocol',sort=True):
        weather=tmax[q.u.to_numpy(int)]
        for threshold in [25,30,35]:
            for family in FAMILIES:
                start,end=q[family+'_start'].to_numpy(float),q[family+'_end'].to_numpy(float)
                observed_start,observed_end=q.observed_start.to_numpy(float),q.observed_end.to_numpy(float)
                part=q[['u','unit','weather_cell','protocol','country','source']].copy()
                part['threshold_c']=threshold;part['family']=family
                part['observed_hot']=q[f'observed_hot_{threshold}'].to_numpy(float)
                for key,value in heat_allocation(weather,start,end,observed_start,observed_end,threshold).items():part[key]=value
                np.testing.assert_allclose(part.net_error,q[f'{family}_hot_{threshold}_error'],rtol=0,atol=1e-10)
                for key,value in window_errors(start-observed_start,end-observed_end).items():part[key]=value
                part['count_mae']=abs(part.net_error);part['shift_mae']=abs(part['shift']);part['duration_mae']=abs(part.duration)
                parts.append(part)
    return pd.concat(parts,ignore_index=True),{str(path):sha(path),str(native):sha(native)}

def exposure_scores(records,replicates):
    rows=[];paired=[];descriptive=[]
    metrics=['count_mae','net_error','gross','extra','missed','cancelled','shift_mae','shift','duration_mae','duration','boundary_mae']
    for (protocol,threshold),group in records.groupby(['protocol','threshold_c'],sort=True):
        base=group[group.family.eq('nonlinear_T')].sort_values('u')
        for family,q in group.groupby('family',sort=True):
            q=q.sort_values('u');assert np.array_equal(base.u,q.u)
            estimates=clustered_estimates(q,q[metrics].to_numpy(float),replicates)
            rows.extend(dict(protocol=protocol,threshold_c=threshold,family=family,metric=key,unit='days',**value)
                for key,value in zip(metrics,estimates))
            if family=='residual_MLP':
                difference=q[metrics].to_numpy(float)-base[metrics].to_numpy(float)
                estimates=clustered_estimates(q,difference,replicates)
                paired.extend(dict(protocol=protocol,threshold_c=threshold,family='mlp_minus_beta',metric=key,unit='days',**value)
                    for key,value in zip(metrics,estimates))
            zero=q.net_error.abs().lt(1e-10);heat=q.observed_hot.gt(0);wrong=q.gross.gt(1e-10)
            denominator=int((zero&heat).sum());numerator=int((zero&heat&wrong).sum())
            descriptive.append(dict(protocol=protocol,threshold_c=threshold,family=family,
                observations=len(q),mean_gross=q.gross.mean(),mean_abs_net=q.count_mae.mean(),
                cancelled_share=q.cancelled.sum()/q.gross.sum() if q.gross.sum()>0 else None,
                zero_count_error_observed_heat=denominator,zero_count_error_wrong_hot_days=numerator,
                wrong_days_among_zero_count_with_heat_fraction=numerator/denominator if denominator else None))
    return pd.DataFrame(rows),pd.DataFrame(paired),pd.DataFrame(descriptive)

def window_scores(records,replicates):
    parts=[];scores=[]
    for protocol,group in records[records.threshold_c.eq(30)].groupby('protocol',sort=True):
        base=group[group.family.eq('nonlinear_T')].sort_values('u')
        for family,q in group.groupby('family',sort=True):
            if family=='nonlinear_T':continue
            q=q.sort_values('u');assert np.array_equal(q.u,base.u)
            values=window_effects(base['shift'],base.duration,q['shift'],q.duration)
            part=q[['u','unit','weather_cell','protocol','family']].copy()
            for key,value in values.items():part[key]=value
            parts.append(part)
            estimates=clustered_estimates(part,part[list(values)].to_numpy(float),replicates)
            scores.extend(dict(protocol=protocol,family=family,metric=key,unit='days',**value)
                for key,value in zip(values,estimates))
    return pd.concat(parts,ignore_index=True),pd.DataFrame(scores)

def run(base=BASE,replicates=2000):
    base=release_directory(base);folder=base/'analysis';folder.mkdir(exist_ok=True)
    intervals,inputs=interval_records(base)
    interval_summary=interval_scores(intervals,replicates)
    exposure,more_inputs=exposure_records(base);inputs.update(more_inputs)
    exposure_summary,paired,descriptive=exposure_scores(exposure,replicates)
    window_records,window_summary=window_scores(exposure,replicates)
    outputs={
        'insight_interval_records.csv.gz':intervals,'insight_interval_scores.csv':interval_summary,
        'insight_exposure_records.csv.gz':exposure,'insight_exposure_scores.csv':exposure_summary,
        'insight_exposure_paired.csv':paired,'insight_exposure_descriptives.csv':descriptive,
        'insight_window_records.csv.gz':window_records,'insight_window_scores.csv':window_summary}
    for name,frame in outputs.items():
        frame.to_csv(folder/name,index=False,compression={'method':'gzip','mtime':0} if name.endswith('.gz') else None)
    inputs[str(Path(__file__))]=sha(__file__)
    summary=dict(complete=True,version=VERSION,exploratory_post_fit=True,model_training_performed=False,
        input_sha256=inputs,output_sha256={name:sha(folder/name) for name in outputs},
        interval_support='C2D2 common-finite nonterminal observations with finite next-stage boundaries under all five families; terminal R6 excluded.',
        interval_estimand='Symmetric two-order decomposition of model-minus-beta MAE and signed bias into interval-center shift and width change; this does not identify unobserved arrival accuracy.',
        exposure_support='Exact original common-finite DWD German exposure cohorts; fractional daily hot-day overlap retained.',
        exposure_identity='net error = extra - missed; gross misassigned exposure = extra + missed = absolute net error + 2 min(extra,missed).',
        window_identity='Average absolute boundary error = max(abs(common shift),abs(duration error)/2).',
        window_decomposition='Symmetric two-order decomposition of boundary MAE change into window-position and duration-error contributions on identical dated sequences.',
        uncertainty='Pointwise whole-weather-cell percentile intervals; 2000 draws overall and 1000 within stages or zones; fixed forecasts and cohorts.',
        selection='No model or threshold selection from these exploratory diagnostics; original Tmax30 primary and25/35 sensitivities retained.')
    dump(folder/'insight_summary.json',summary)
    return summary

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--base',type=Path,default=BASE);parser.add_argument('--replicates',type=int,default=2000)
    args=parser.parse_args();result=run(args.base,args.replicates)
    print(json.dumps(dict(complete=result['complete'],outputs=len(result['output_sha256']))))
