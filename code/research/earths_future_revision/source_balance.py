"""Prespecified source, spatial and composition sensitivities of saved predictions."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

from data_paths import dataset_file
from model.common.schema import FAMILIES, STAGES
from simulation.common.data import BASE, ROOT
from simulation.runner import dump
from .source_balance_fit import DEST, CASES, MASSES, sha, date_targets

ERRORS=[f+'_error_days' for f in FAMILIES]
METHODS=['record','source','location','zone_location','shared','shared_record','shared_source','DWD','C2D2']


def evaluation_design(frame, method):
    """Return normalization strata, fixed record weights, and explicit support mask."""
    d=frame.copy();mask=np.ones(len(d),bool)
    if method in ['DWD','C2D2']:
        mask=d.source.eq(method).to_numpy();d=d.loc[mask].copy()
        method='record'
    elif method.startswith('shared'):
        sources=['DWD','C2D2']
        years=[set(d.loc[d.source.eq(s),'year']) for s in sources]
        shared_years=set.intersection(*years)
        in_years=d.year.isin(shared_years)
        keys=['stage','en_zone']
        cells=[set(map(tuple,d.loc[in_years & d.source.eq(s),keys].drop_duplicates().to_numpy())) for s in sources]
        shared=set.intersection(*cells)
        mask=in_years.to_numpy() & np.array([tuple(v) in shared for v in d[keys].to_numpy()])
        d=d.loc[mask].copy()
        method={'shared_record':'record','shared_source':'source'}.get(method,method)
    if d.empty:
        return np.array([],str),np.array([],float),mask
    if method=='record':
        strata=pd.Series('all',index=d.index);base=np.ones(len(d))
    elif method=='source':
        strata=d.source;base=np.ones(len(d))
    elif method=='location':
        strata=pd.Series('all',index=d.index)
        base=1/d.groupby('weather_cell').source.transform('size').to_numpy()
    elif method=='zone_location':
        strata=d.en_zone
        base=1/d.groupby(['en_zone','weather_cell']).source.transform('size').to_numpy()
    elif method=='shared':
        strata=d[['source','stage','en_zone']].astype(str).agg('|'.join,axis=1)
        keys=['source','stage','en_zone']
        sites=d.groupby(keys).weather_cell.transform('nunique').to_numpy()
        years=d.groupby(keys+['weather_cell']).year.transform('nunique').to_numpy()
        records=d.groupby(keys+['weather_cell','year']).source.transform('size').to_numpy()
        base=1/(sites*years*records)
    else:raise ValueError('Unknown weighting method: '+method)
    codes=pd.factorize(strata,sort=True)[0]
    sums=np.bincount(codes,weights=base)
    weights=base/sums[codes]/len(sums)
    if not np.isfinite(weights).all() or not np.isclose(weights.sum(),1):
        raise ValueError('Invalid evaluation weights')
    return codes,weights,mask


def cluster_estimates(frame, values, strata, weights, replicates=2000, seed=20261108):
    """Positive shared cell multipliers preserve source/stratum target masses."""
    values=np.asarray(values,float)
    if values.ndim!=2 or len(values)!=len(frame) or not np.isfinite(values).all():
        raise ValueError('Aligned finite model values required')
    cell,cells=pd.factorize(frame.weather_cell,sort=True)
    draws=np.random.default_rng(seed).exponential(size=(replicates,len(cells)))
    boot=np.zeros((replicates,values.shape[1]))
    point=weights@values
    for h in np.unique(strata):
        active=strata==h;mass=weights[active].sum()
        den=np.bincount(cell[active],weights=weights[active],minlength=len(cells))
        num=np.column_stack([np.bincount(cell[active],weights=weights[active]*values[active,j],
            minlength=len(cells)) for j in range(values.shape[1])])
        boot+=mass*(draws@num)/(draws@den)[:,None]
    intervals=np.quantile(boot,[.025,.975],axis=0)
    return point,intervals[0],intervals[1]


def summarize(frame, *, outcome, error_policy, replicates=2000):
    rows,support=[],[]
    common=frame[np.isfinite(frame[ERRORS]).all(axis=1)].copy()
    for method in METHODS:
        h,w,mask=evaluation_design(common,method)
        q=common.loc[mask]
        support.append(dict(outcome=outcome,error_policy=error_policy,method=method,
            eligible_records=len(frame),common_finite_records=len(common),scored_records=len(q),
            weather_cells=q.weather_cell.nunique(),source_counts=q.source.value_counts().to_dict(),
            zones=sorted(q.en_zone.unique().tolist()),stages=sorted(q.stage.unique().tolist()),
            years=sorted(map(int,q.year.unique())),target_strata=int(len(np.unique(h)))))
        if q.empty:continue
        e=q[ERRORS].to_numpy(float);beta=FAMILIES.index('nonlinear_T')
        other=[i for i,f in enumerate(FAMILIES) if f!='nonlinear_T']
        values=np.column_stack([abs(e),e,*[abs(e[:,j])-abs(e[:,beta]) for j in other]])
        point,low,high=cluster_estimates(q,values,h,w,replicates)
        for k,(metric,names) in enumerate([('mae_days',list(FAMILIES)),('bias_days',list(FAMILIES)),
                ('mae_minus_beta_days',[FAMILIES[i] for i in other])]):
            offset=k*len(FAMILIES)
            for j,family in enumerate(names):
                at=offset+j
                rows.append(dict(outcome=outcome,error_policy=error_policy,method=method,
                    family=family,metric=metric,value=float(point[at]),low=float(low[at]),high=float(high[at]),
                    records=len(q),weather_cells=q.weather_cell.nunique()))
    return pd.DataFrame(rows),support


def frozen_records():
    labels=pd.read_csv(dataset_file(BASE,'labels.csv.gz'),low_memory=False)
    saved=pd.read_csv(BASE/'analysis/day_predictions.csv.gz',low_memory=False)
    frames=[]
    for protocol in ['random','spatial','temporal_2011']:
        cases=[f'random_f{i}_w0.25' for i in range(5)] if protocol=='random' else (
            [f'spatial_f{i}_w0.25' for i in range(5)] if protocol=='spatial' else ['temporal_f0_w0.25_before2011'])
        for case in cases:
            with np.load(BASE/'fits'/case/'stage_schedules.npz') as z:
                assert tuple(z['stage_order'])==STAGES
                u=z['u'];q=labels[labels.u.isin(u)].copy();at=pd.Index(u).get_indexer(q.u)
                q=q[['label_id','u','unit','source','weather_cell','year','en_zone','stage','stage_index','elapsed_days']]
                q['case']=case;q['protocol']=protocol
                for family in FAMILIES:
                    q[family+'_error_days']=z[family][at,q.stage_index.to_numpy(int)]-q.elapsed_days.to_numpy(float)
            frames.append(q)
    result=pd.concat(frames,ignore_index=True)
    if result.duplicated(['protocol','label_id']).any():raise ValueError('Duplicate frozen evaluation identity')
    keys=['protocol','label_id']
    original=saved[keys+ERRORS].rename(columns={k:'benchmark_'+k for k in ERRORS})
    result=result.merge(original,on=keys,how='left',validate='one_to_one')
    return result


def evaluate(replicates=2000):
    DEST.mkdir(parents=True,exist_ok=True)
    records=frozen_records()
    records.to_csv(DEST/'frozen_date_records.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    scores,support=[],[]
    for protocol,q in records.groupby('protocol',sort=False):
        for policy in ['common_date','benchmark_operator']:
            frame=q.copy()
            if policy=='benchmark_operator':
                for name in ERRORS:frame[name]=frame['benchmark_'+name]
            a,b=summarize(frame,outcome='phenology',error_policy=policy,replicates=replicates)
            scores.append(a.assign(protocol=protocol));support.extend(dict(protocol=protocol,**v) for v in b)
        print('Evaluated '+protocol+' phenology',flush=True)
    exposures=pd.read_csv(DEST.parent/'observations/native_exposure_records.csv.gz',low_memory=False)
    for (protocol,threshold),q in exposures.groupby(['protocol','threshold_c']):
        q=q.copy();q['stage']='R1_R3'
        for family in FAMILIES:q[family+'_error_days']=q[family+'_exposure_error_days']
        a,b=summarize(q,outcome='exposure',error_policy='common_recorded_window',replicates=replicates)
        scores.append(a.assign(protocol=protocol,threshold_c=threshold))
        support.extend(dict(protocol=protocol,threshold_c=threshold,**v) for v in b)
        print(f'Evaluated {protocol} exposure {threshold:g} C',flush=True)
    table=pd.concat(scores,ignore_index=True)
    table.to_csv(DEST/'evaluation_scores.csv',index=False)
    dump(DEST/'evaluation_support.json',support)
    support_table=[]
    for row in support:
        row=row.copy()
        for key in ['source_counts','zones','stages','years']:row[key]=json.dumps(row[key])
        support_table.append(row)
    pd.DataFrame(support_table).to_csv(DEST/'evaluation_support.csv',index=False)
    # Transparent source/stage/zone/year support, before any balancing restriction.
    counts=records.groupby(['protocol','source','stage','en_zone','year']).agg(
        records=('label_id','size'),weather_cells=('weather_cell','nunique')).reset_index()
    counts.to_csv(DEST/'source_composition.csv',index=False)
    dump(DEST/'evaluation_complete.json',dict(complete=True,replicates=replicates,
        date_error_policy='Both DWD and C2D2 use simulated arrival minus recorded day',
        original_operator_sensitivity=True,bootstrap='Shared whole-weather-cell Exp(1) multipliers, renormalized within fixed target strata',
        source_files={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),dataset_file(BASE,'labels.csv.gz'),
            BASE/'analysis/day_predictions.csv.gz',DEST.parent/'observations/native_exposure_records.csv.gz']},
        files={n:sha(DEST/n) for n in ['frozen_date_records.csv.gz','evaluation_scores.csv','evaluation_support.json',
            'evaluation_support.csv','source_composition.csv']}))


def summarize_fits(replicates=2000):
    frames=[]
    for mass in MASSES:
        for case in CASES:
            folder=DEST/'fits'/f'dwd_{mass:g}'/case.name
            proof=json.loads((folder/'complete.json').read_text())
            for name,digest in proof['files'].items():
                if sha(folder/name)!=digest:raise ValueError('Changed refit artifact '+name)
            q=pd.read_csv(folder/'predictions.csv.gz',low_memory=False)
            q['protocol']='spatial' if case.protocol=='spatial' else 'temporal_2011'
            q['dwd_mass']=mass;q['case']=case.name
            frames.append(q)
    records=pd.concat(frames,ignore_index=True)
    # Identical test records for every source mass and every model within a protocol.
    ids=[]
    for protocol,g in records.groupby('protocol'):
        finite=g[np.isfinite(g[ERRORS]).all(axis=1)]
        counts=finite.groupby('label_id').dwd_mass.nunique()
        ids.append((protocol,set(counts[counts.eq(len(MASSES))].index)))
    scores,support,weight_contrasts,availability=[],[],[],[]
    for (protocol,mass),g in records.groupby(['protocol','dwd_mass']):
        for source,q in [('all',g),*list(g.groupby('source'))]:
            for family in FAMILIES:
                availability.append(dict(protocol=protocol,dwd_mass=mass,source=source,family=family,
                    eligible_records=len(q),finite_records=int(np.isfinite(q[family+'_error_days']).sum())))
    for protocol,common in ids:
        baseline=records[(records.protocol==protocol)&(records.dwd_mass==.5)&records.label_id.isin(common)].set_index('label_id')
        for mass in MASSES:
            q=records[(records.protocol==protocol)&(records.dwd_mass==mass)&records.label_id.isin(common)]
            a,b=summarize(q,outcome='phenology_refit',error_policy='common_date',replicates=replicates)
            scores.append(a.assign(protocol=protocol,dwd_mass=mass))
            support.extend(dict(protocol=protocol,dwd_mass=mass,**v) for v in b)
            difference=abs(q[ERRORS].to_numpy(float))-abs(baseline.loc[q.label_id,ERRORS].to_numpy(float))
            for method in METHODS:
                h,w,mask=evaluation_design(q,method)
                if not mask.any():continue
                value,low,high=cluster_estimates(q.loc[mask],difference[mask],h,w,replicates)
                for j,family in enumerate(FAMILIES):
                    weight_contrasts.append(dict(protocol=protocol,method=method,dwd_mass=mass,
                        reference_dwd_mass=.5,family=family,value=value[j],low=low[j],high=high[j],
                        records=int(mask.sum()),weather_cells=q.loc[mask].weather_cell.nunique()))
    pd.concat(scores,ignore_index=True).to_csv(DEST/'refit_scores.csv',index=False)
    pd.DataFrame(weight_contrasts).to_csv(DEST/'refit_weight_contrasts.csv',index=False)
    pd.DataFrame(availability).to_csv(DEST/'refit_availability.csv',index=False)
    records.to_csv(DEST/'refit_predictions.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    dump(DEST/'refit_support.json',support)
    dump(DEST/'refit_complete.json',dict(complete=True,source_masses=list(MASSES),cases=len(CASES),
        families=list(FAMILIES),independent_fits=len(CASES)*len(MASSES),
        common_finite_across_all_masses_and_models=True,
        source_files={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),Path(__file__).with_name('source_balance_fit.py')]},
        files={n:sha(DEST/n) for n in ['refit_scores.csv','refit_predictions.csv.gz','refit_support.json',
            'refit_weight_contrasts.csv','refit_availability.csv']}))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--part',choices=['evaluation','fits','all'],default='evaluation')
    args=parser.parse_args()
    if args.part in ['evaluation','all']:evaluate()
    if args.part in ['fits','all']:summarize_fits()


if __name__=='__main__':main()
