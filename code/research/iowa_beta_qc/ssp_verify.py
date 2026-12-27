"""Independent checks of SSP input calendars, cohorts, summaries and inference."""

from data_paths import resolve_legacy_path,WEATHER

from simulation.provenance import verify_recorded_hash,recorded_bytes

from pathlib import Path

import argparse, json, pickle

import numpy as np

import pandas as pd

import torch

from .data import BASE, sha

from simulation.calibration import FAMILIES, predict_bundle

from .ssp_climate import OUT, RAW, MODELS, HISTORICAL, FUTURE

from .ssp_analysis import climate_year, build_inputs
from .published_models import retained_rows

def verify(out=OUT,raw=RAW,replay=True,report_dir=None):
    out,raw=resolve_legacy_path(out),Path(raw);sites=pd.read_csv(out/'sites.csv')
    original_raw=RAW if raw.resolve()==WEATHER.resolve() else raw
    result=json.loads((out/'results_verification.json').read_text())
    download=json.loads((out/'climate_download_verification.json').read_text())
    simulation=json.loads((out/'simulation_verification.json').read_text())
    assert result['complete'] and download['complete'] and simulation['complete']
    assert len(download['files'])==315 and len(simulation['files'])==300
    assert verify_recorded_hash(out / 'sites.csv', download['sites_sha256'])
    for filename,digest in result['results_sha256'].items():assert verify_recorded_hash(out / filename, digest),filename
    reversed_count=0;maximum_reversal=0.;pairs=0;climate_hashes={}
    for filename,digest in download['files'].items():
        path=original_raw/filename;assert verify_recorded_hash(path, digest)
        record=json.loads(recorded_bytes(path.with_suffix('.json')));assert record['sha256']==digest
        assert record['query']['collection']=='NASA/GDDP-CMIP6'
        q=record['query'];assert filename==f'{q["model"]}_{q["scenario"]}_{q["year"]}.npz'
        assert all(i.startswith(f'{q["scenario"]}_{q["model"]}_') for i in record['source']['ids'])
        year=q['year'];dates,temp,cells,stored_digest=climate_year(q['model'],q['scenario'],year,raw)
        assert stored_digest==digest
        assert np.array_equal(dates,pd.date_range(f'{year}-01-01',f'{year}-12-31').values.astype('datetime64[D]'))
        assert temp.shape==(1835,len(dates),2)
        reversed_count+=int((temp[:,:,0]>temp[:,:,1]).sum())
        maximum_reversal=max(maximum_reversal,float(np.nanmax(temp[:,:,0]-temp[:,:,1])))
        pairs+=temp.shape[0]*temp.shape[1]
        climate_hashes[filename]=digest
    # Accumulate period means independently from the individual prediction files.
    complete=np.ones(len(sites),bool);period_means={};prediction_hashes={}
    availability=pd.read_csv(out/'prediction_availability.csv').set_index(['gcm','scenario','year','family','stage'])
    for model in MODELS:
        for scenario,years in [('historical',HISTORICAL),('ssp245',FUTURE),('ssp585',FUTURE)]:
            by_year=[]
            for year in years:
                filename=f'{model}_{scenario}_{year}.npz';path=out/'predictions'/filename
                assert verify_recorded_hash(path, simulation['files'][filename])
                record=json.loads(path.with_suffix('.json').read_text());assert verify_recorded_hash(path, record['sha256'])
                assert verify_recorded_hash(Path(__file__).with_name('ssp_analysis.py'), record['signature']['code_sha256'])
                assert verify_recorded_hash(out / 'sites.csv', record['signature']['sites_sha256'])
                next_scenario='ssp245' if scenario=='historical' and year==2014 else scenario
                assert record['signature']['climate_sha256']==[download['files'][filename],
                    download['files'][f'{model}_{next_scenario}_{year+1}.npz']]
                for case,digest in record['signature']['fit_sha256'].items():assert verify_recorded_hash(BASE / 'fits' / case / 'bundle.pkl', digest)
                with np.load(path) as z:
                    assert np.array_equal(z['weather_cell'],sites.weather_cell)
                    endpoints=np.stack([z[f][:,[10,16]].astype(float) for f in FAMILIES],axis=1)
                    next_year_offset=(pd.Timestamp(year=year+1,month=1,day=1)-pd.Timestamp(year=year,month=1,day=1)).days-sites.sowing_doy.to_numpy()+1
                    for family in FAMILIES:
                        for hi,stage in enumerate(z['stage_order']):
                            values=z[family][:,hi];row=availability.loc[(model,scenario,year,family,stage)]
                            assert row.finite_sites==int(np.isfinite(values).sum())
                            assert row.same_year_sites==int((np.isfinite(values)&(values<next_year_offset)).sum())
                    complete &= np.isfinite(endpoints).all(axis=(1,2))
                    by_year.append(endpoints)
                prediction_hashes[filename]=sha(path)
            period_means[(model,scenario)]=np.mean(np.stack(by_year),axis=0)
    kept=pd.read_csv(out/'complete_sites.csv')
    assert np.array_equal(kept.weather_cell,sites.loc[complete,'weather_cell'])
    rows=retained_rows(pd.read_csv(out/'gcm_responses.csv'));independent=[]
    for row in rows.itertuples():
        mask=complete.copy()
        if row.en_zone!='all':mask &= sites.en_zone.eq(row.en_zone).to_numpy()
        fi=FAMILIES.index(row.family)
        h=period_means[(row.gcm,'historical')][mask,fi]
        f=period_means[(row.gcm,row.scenario)][mask,fi]
        if row.metric=='R6_date_change':value=np.mean(f[:,1])-np.mean(h[:,1])
        else:value=np.mean(f[:,1]-f[:,0])-np.mean(h[:,1]-h[:,0])
        np.testing.assert_allclose(value,row.value,rtol=0,atol=1e-10)
        assert int(mask.sum())==row.sites
        independent.append(value)
    summary=retained_rows(pd.read_csv(out/'ensemble_responses.csv'))
    for row in summary.itertuples():
        q=rows[rows.scenario.eq(row.scenario)&rows.family.eq(row.family)&rows.metric.eq(row.metric)&rows.en_zone.eq(row.en_zone)]
        assert len(q)==5
        np.testing.assert_allclose([q.value.mean(),q.value.min(),q.value.max()],[row.value,row.minimum,row.maximum],rtol=0,atol=1e-10)
    maximum=0.;replayed=0
    if replay:
        torch.set_num_threads(2)
        # Fixed, data-independent cells from each spatial fold, all GCMs and SSPs.
        for case,group in sites.groupby('case'):
            ids=group.index.to_numpy()[::max(1,len(group)//3)][:3]
            local=sites.loc[ids].reset_index(drop=True);local['u']=np.arange(len(local));local['site']=local.weather_cell
            with (BASE/'fits'/case/'bundle.pkl').open('rb') as stream:bundle=pickle.load(stream)
            for model in MODELS:
                for scenario,year in [('historical',1995),('ssp245',2041),('ssp585',2060)]:
                    a=climate_year(model,scenario,year,raw);b=climate_year(model,scenario,year+1,raw)
                    w,c,valid=build_inputs(local,np.r_[a[0],b[0]],np.concatenate([a[1],b[1]],axis=1),a[2],year)
                    assert valid.all()
                    p=predict_bundle(bundle,w,np.full(len(ids),367),c,local,np.arange(len(ids)))
                    with np.load(out/'predictions'/f'{model}_{scenario}_{year}.npz') as expected:
                        for family in FAMILIES:
                            np.testing.assert_allclose(p[family],expected[family][ids],rtol=0,atol=3e-4,equal_nan=True)
                            finite=np.isfinite(p[family])
                            if finite.any():maximum=max(maximum,float(np.max(abs(p[family][finite]-expected[family][ids][finite]))))
                    replayed+=len(ids)
    proof=dict(complete=True,climate_files=len(climate_hashes),prediction_files=len(prediction_hashes),
        independent_response_estimates=len(independent),complete_sites=int(complete.sum()),
        original_temperature_pairs=pairs,reversed_temperature_pairs=reversed_count,maximum_reversal_C=maximum_reversal,
        replayed_sequences=replayed,replay_maximum_difference_d=maximum,
        source_verification_sha256={p.name:sha(p) for p in [out/'climate_download_verification.json',out/'simulation_verification.json',out/'results_verification.json']},
        code_sha256={p.name:sha(p) for p in [Path(__file__),Path(__file__).with_name('ssp_analysis.py'),
            Path(__file__).with_name('ssp_results.py'),Path(__file__).with_name('ssp_climate.py'),Path(__file__).with_name('ssp_sites.py')]})
    report = Path(report_dir) if report_dir is not None else out
    report.mkdir(parents=True, exist_ok=True)
    (report/'ssp_independent_verification.json' if report_dir is not None else report/'independent_verification.json').write_text(json.dumps(proof,indent=2)+'\n')
    print(json.dumps(proof,indent=2));return proof

def evidence(out=OUT):
    out=resolve_legacy_path(out);proof=json.loads((out/'independent_verification.json').read_text())
    assert proof['complete'] and proof['replayed_sequences']>0
    for name,digest in proof['source_verification_sha256'].items():assert verify_recorded_hash(out / name, digest)
    for name,digest in proof['code_sha256'].items():assert verify_recorded_hash(Path(__file__).with_name(name), digest)
    return dict(complete=True,ssp_climate_models=5,ssp_scenarios=2,independent_verification_sha256=sha(out/'independent_verification.json'))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--no-replay',action='store_true');parser.add_argument('--report-dir',type=Path)
    args=parser.parse_args();verify(replay=not args.no_replay,report_dir=args.report_dir)
