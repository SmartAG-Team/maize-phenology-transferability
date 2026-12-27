"""Independent grouping-based checks of weighting, cohorts and fit isolation."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from simulation.runner import dump
from .source_balance_fit import DEST,CASES,MASSES,sha,ROOT
from .source_balance import ERRORS,FAMILIES


def group_mean(frame, values, method):
    """Recompute each estimand by nested means, without evaluation weight helpers."""
    d=frame[['source','weather_cell','en_zone','stage','year']].copy()
    columns=[f'x{i}' for i in range(values.shape[1])]
    d[columns]=values
    if method.startswith('shared'):
        years=set(d[d.source=='DWD'].year)&set(d[d.source=='C2D2'].year)
        d=d[d.year.isin(years)]
        a=set(map(tuple,d.loc[d.source=='DWD',['stage','en_zone']].to_numpy()))
        b=set(map(tuple,d.loc[d.source=='C2D2',['stage','en_zone']].to_numpy()))
        d=d[[tuple(v) in (a&b) for v in d[['stage','en_zone']].to_numpy()]]
        if method=='shared':
            return d.groupby(['source','stage','en_zone','weather_cell','year'])[columns].mean().groupby(
                ['source','stage','en_zone','weather_cell']).mean().groupby(['source','stage','en_zone']).mean().mean().to_numpy()
        method={'shared_source':'source','shared_record':'record'}[method]
    if method in ['DWD','C2D2']:d=d[d.source==method];method='record'
    if method=='record':return d[columns].mean().to_numpy()
    if method=='source':return d.groupby('source')[columns].mean().mean().to_numpy()
    if method=='location':return d.groupby('weather_cell')[columns].mean().mean().to_numpy()
    if method=='zone_location':return d.groupby(['en_zone','weather_cell'])[columns].mean().groupby('en_zone').mean().mean().to_numpy()
    raise ValueError(method)


def verify_preserved_scores(records,scores):
    """Reconstruct legacy point scores without reopening their fitting cache."""
    checked=0
    for row in scores.itertuples():
        q=records if row.source=='all' else records[records.source==row.source]
        if row.metric=='availability':
            value=np.isfinite(q[row.model+'_error_d']).mean()
        else:
            q=q[q.common_finite]
            error=q[row.model+'_error_d']
            if row.metric=='mae_d':value=error.abs().mean()
            elif row.metric=='bias_d':value=error.mean()
            elif row.metric=='mae_minus_beta_d':value=(error.abs()-q.nonlinear_T_error_d.abs()).mean()
            else:raise ValueError('Unknown preserved calibration metric: '+row.metric)
        if not np.isclose(value,row.value,rtol=0,atol=1e-10):
            raise ValueError('Changed preserved calibration score: '+str(row))
        checked+=1
    return checked


def verify_preserved_calibration():
    folder=DEST.parent/'calibration'
    # The old fitting cache stays tied to its original code. Its saved numerical
    # results can be independently reconstructed without authorizing new fitting.
    proof=json.loads((folder/'summary.json').read_text())
    for name,digest in proof['output_sha256'].items():assert sha(folder/name)==digest,name
    checks=0
    for records,scores in [('spatial_predictions.csv.gz','spatial_scores.csv'),
            ('warm_weather/predictions.csv.gz','warm_weather/scores.csv'),
            ('warm_weather/direct_warm/predictions.csv.gz','warm_weather/direct_warm/scores.csv')]:
        checks+=verify_preserved_scores(pd.read_csv(folder/records,low_memory=False),pd.read_csv(folder/scores))
    result=dict(complete=True,recomputed_point_estimates=checks,new_fitting=False,
        original_fitting_cache_rebound=False,method='Read-only reconstruction from verified archived prediction records')
    dump(DEST/'preserved_calibration_verification.json',result)
    return result


def verify_evaluation():
    scores=pd.read_csv(DEST/'evaluation_scores.csv');r=pd.read_csv(DEST/'frozen_date_records.csv.gz',low_memory=False)
    exposure=pd.read_csv(DEST.parent/'observations/native_exposure_records.csv.gz',low_memory=False)
    maximum=0.;checked=0
    for (outcome,policy,protocol,threshold,method),g in scores.groupby(
            ['outcome','error_policy','protocol','threshold_c','method'],dropna=False):
        if outcome=='phenology':
            q=r[r.protocol==protocol].copy()
            if policy=='benchmark_operator':
                for col in ERRORS:q[col]=q['benchmark_'+col]
        else:
            q=exposure[(exposure.protocol==protocol)&(exposure.threshold_c==threshold)].copy();q['stage']='R1_R3'
            for f in FAMILIES:q[f+'_error_days']=q[f+'_exposure_error_days']
        q=q[np.isfinite(q[ERRORS]).all(axis=1)]
        errors=q[ERRORS].to_numpy(float)
        means=group_mean(q,np.column_stack([abs(errors),errors]),method)
        for row in g.itertuples():
            k=FAMILIES.index(row.family)
            expected=means[k] if row.metric=='mae_days' else (means[k+5] if row.metric=='bias_days' else means[k]-means[1])
            diff=abs(row.value-expected);maximum=max(maximum,diff);checked+=1
            assert diff<1e-10,(row,expected)
    for record in ['evaluation_complete.json']:
        proof=json.loads((DEST/record).read_text())
        for n,digest in proof['files'].items():assert sha(DEST/n)==digest,n
        for n,digest in proof['source_files'].items():assert sha(ROOT/n)==digest,n
    result=dict(complete=True,method='Independent nested group means, no evaluation-weight helper',
        checked_estimates=checked,maximum_absolute_difference_d=maximum,
        inputs={n:sha(DEST/n) for n in ['evaluation_scores.csv','frozen_date_records.csv.gz']},
        verification_source_sha256=sha(__file__))
    dump(DEST/'evaluation_independent_verification.json',result)
    return result


def verify_fits():
    checked=0
    for mass in MASSES:
        for case in CASES:
            folder=DEST/'fits'/f'dwd_{mass:g}'/case.name
            proof=json.loads((folder/'complete.json').read_text())
            for name,digest in proof['files'].items():assert sha(folder/name)==digest,name
            dependencies=json.loads((folder/'dependencies.json').read_text())
            assert hashlib.sha256(json.dumps(dependencies,sort_keys=True).encode()).hexdigest()==proof['signature']['dependency_fingerprint_sha256']
            for name,digest in dependencies['source_sha256'].items():assert sha(ROOT/name)==digest,name
            from data_paths import dataset_file
            from simulation.common.data import BASE
            assert sha(dataset_file(BASE,'manifest.json'))==dependencies['input_manifest_sha256']
            for name,digest in dependencies['input_table_sha256'].items():
                assert sha(dataset_file(BASE,name+'.csv.gz'))==digest,name
            membership=pd.read_csv(folder/'memberships.csv.gz',low_memory=False)
            assert membership.u.is_unique
            ref=pd.read_csv(ROOT/'data/simulation_results/iowa_beta_qc_20261029/fits'/case.name/'memberships.csv.gz',
                usecols=['unit','role']).set_index('unit')
            assert membership.set_index('unit').role.eq(ref.loc[membership.unit,'role']).all()
            groups={role:set(q.random_group) for role,q in membership.groupby('role')}
            for left,right in [('training','validation'),('training','test'),('validation','test')]:
                assert not groups[left]&groups[right]
            receipt=json.loads((folder/'fit_receipt.json').read_text())
            for role in ['training','validation','final']:
                for source,expected in [('DWD',mass),('C2D2',1-mass)]:
                    assert np.isclose(receipt['source_masses'][role]['sources'][source]['total_weight'],expected)
            test=set(membership.loc[membership.role=='test','u'])
            source=set(membership.loc[membership.role.isin(['training','validation']),'u'])
            r=receipt['fitting']
            for name in ['final_source_units','normalization_units']:
                assert set(r[name])<=source and not set(r[name])&test
            for teachers in r['teacher_memberships'].values():
                for row in teachers:
                    assert not set(row.get('fit_units',[]))&set(row.get('held_units',[]))
                    for name in ['fit_units','held_units','selection_fit_units','selection_tune_units']:
                        assert set(row.get(name,[]))<=source and not set(row.get(name,[]))&test
            checked+=1
    # Check reported paired MAE contrasts independently on every declared matched cohort.
    scores=pd.read_csv(DEST/'refit_scores.csv')
    records=pd.read_csv(DEST/'refit_predictions.csv.gz',low_memory=False)
    maximum=0.;checks=0
    for protocol,q in records.groupby('protocol'):
        valid=q[np.isfinite(q[ERRORS]).all(axis=1)].groupby('label_id').dwd_mass.nunique()
        common=set(valid[valid==len(MASSES)].index)
        for mass in MASSES:
            d=q[(q.dwd_mass==mass)&q.label_id.isin(common)]
            for method,g in scores[(scores.protocol==protocol)&(scores.dwd_mass==mass)].groupby('method'):
                e=d[ERRORS].to_numpy(float);means=group_mean(d,np.c_[abs(e),e],method)
                for row in g.itertuples():
                    j=FAMILIES.index(row.family)
                    expected=means[j] if row.metric=='mae_days' else (means[j+5] if row.metric=='bias_days' else means[j]-means[1])
                    maximum=max(maximum,abs(expected-row.value));checks+=1
                    assert abs(expected-row.value)<1e-10
    result=dict(complete=True,verified_fitted_bundles=checked,models=checked*len(FAMILIES),
        independent_score_checks=checks,maximum_absolute_difference_d=maximum,
        checks=['Original outer and tuning memberships unchanged','Whole-group test exclusion',
            'Current calibration/model dependencies and source input tables match pre-fit fingerprints',
            'Declared source mass in training, tuning and final fitting','Source-only normalizers and nested teachers',
            'Common finite records across every source mass and family','Independent nested-mean scoring'],
        verification_source_sha256=sha(__file__))
    dump(DEST/'refit_independent_verification.json',result)
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--part',choices=['evaluation','fits','preserved_calibration','all'],default='all');a=p.parse_args()
    results={}
    if a.part in ['evaluation','all']:results['evaluation']=verify_evaluation()
    if a.part in ['fits','all']:results['fits']=verify_fits()
    if a.part in ['preserved_calibration','all']:results['preserved_calibration']=verify_preserved_calibration()
    print(json.dumps(results,indent=2))


if __name__=='__main__':main()
