"""Europe-wide, spatial-test inter-model differences in historical heat exposure."""

from simulation.common.weather_store import open_native_inputs
from data_paths import release_directory, resolve_legacy_path

from data_paths import dataset_file

from simulation.provenance import verify_recorded_hash

from pathlib import Path

import json

import numpy as np

import pandas as pd

from .data import BASE, ROOT, sha

from .published_models import FAMILIES

from .exposure import integrate_windows, START, END

OUT=ROOT/'data/simulation_results/iowa_europe_exposure_20261031'

def build(base=BASE,out=OUT):
    base,out=release_directory(base),resolve_legacy_path(out);out.mkdir(parents=True,exist_ok=True)
    units=pd.read_csv((dataset_file(base, 'units.csv.gz')));parts=[];availability=[]
    paths=[(dataset_file(base, 'units.csv.gz')),(dataset_file(base, 'native_inputs.npz'))]
    with open_native_inputs(paths[1]) as a:weather=a['raw'][:,:,1].astype(float);lengths=a['lengths']
    seen=[]
    for path in sorted((base/'fits').glob('spatial*/stage_schedules.npz')):
        paths.append(path)
        with np.load(path) as a:
            u=a['u'];seen.extend(u.tolist());frame=units.set_index('u').loc[u].reset_index()
            valid={}
            for family in FAMILIES:
                start,end=a[family][:,START].astype(float),a[family][:,END].astype(float)
                valid[family]=np.isfinite(start)&np.isfinite(end)&(start>=0)&(end>start)&(end<=lengths[u])
            common=np.logical_and.reduce(list(valid.values()))
            for family in FAMILIES:
                z=frame[['u','source','country','en_zone']].copy();z['family']=family;z['available']=valid[family];z['common_available']=common;availability.append(z)
            g=frame[common].copy();ui=u[common]
            for family in FAMILIES:
                schedule=a[family][common].astype(float);start,end=schedule[:,START],schedule[:,END]
                values=integrate_windows(weather[ui],start,end)
                p=g[['u','unit','source','latitude','longitude','year','sowing_date','weather_cell','country','en_zone']].copy()
                p['family']=family;p['start_d']=start;p['end_d']=end
                for k,v in values.items():p[k+'_d' if k.startswith('hot') or k=='duration' else k]=v
                # Independently replay a sample with a prefix antiderivative.
                for j in range(min(5,len(p))):
                    days=(weather[ui[j]]>=30).astype(float);prefix=np.r_[0.,np.cumsum(days)]
                    def primitive(x):
                        k=min(int(np.floor(x)),len(days));return prefix[k]+(x-k)*days[k] if k<len(days) else prefix[k]
                    assert np.isclose(primitive(end[j])-primitive(start[j]),values['hot_30'][j],atol=1e-10,rtol=0)
                parts.append(p)
    assert len(seen)==len(set(seen))==len(units) and set(seen)==set(units.u)
    records=pd.concat(parts,ignore_index=True)
    assert not records.duplicated(['u','family']).any()
    records['latitude']=records.latitude.round(6);records['longitude']=records.longitude.round(6)
    records['location_id']=[f'{s}:{lat:.6f}:{lon:.6f}' for s,lat,lon in records[['source','latitude','longitude']].itertuples(index=False,name=None)]
    records.to_csv(out/'unit_exposures.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    avail=pd.concat(availability,ignore_index=True);avail.to_csv(out/'unit_availability.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    assert records.groupby('location_id').en_zone.nunique().eq(1).all()
    locations=records.groupby(['location_id','source','latitude','longitude','en_zone','family'],dropna=False).agg(units=('u','size'),years=('year','nunique'),hot_25_d=('hot_25_d','mean'),hot_30_d=('hot_30_d','mean'),hot_35_d=('hot_35_d','mean'),duration_d=('duration_d','mean')).reset_index()
    assert not locations.duplicated(['location_id','family']).any()
    locations.to_csv(out/'location_exposures.csv',index=False)
    keys=['u','unit','location_id','source','latitude','longitude','country','en_zone']
    spread=records.pivot(index=keys,columns='family',values='hot_30_d').reset_index();spread.columns.name=None
    spread['range_d']=spread[list(FAMILIES)].max(axis=1)-spread[list(FAMILIES)].min(axis=1)
    spread['mlp_minus_beta_d']=spread.residual_MLP-spread.nonlinear_T
    spread.to_csv(out/'unit_model_ranges.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    local=spread.groupby(['location_id','source','latitude','longitude','en_zone']).agg(units=('u','size'),range_d=('range_d','mean'),mlp_minus_beta_d=('mlp_minus_beta_d','mean')).reset_index()
    assert local.units.sum()==spread.u.nunique()
    local.to_csv(out/'location_model_ranges.csv',index=False)
    zones=locations.groupby(['en_zone','family']).agg(locations=('location_id','size'),units=('units','sum'),hot_25_d=('hot_25_d','mean'),hot_30_d=('hot_30_d','mean'),hot_35_d=('hot_35_d','mean'),duration_d=('duration_d','mean')).reset_index()
    zones.to_csv(out/'zone_exposures.csv',index=False)
    model=locations.groupby('family').agg(locations=('location_id','size'),units=('units','sum'),hot_25_d=('hot_25_d','mean'),hot_30_d=('hot_30_d','mean'),hot_35_d=('hot_35_d','mean'),duration_d=('duration_d','mean')).reset_index()
    model.to_csv(out/'overall_exposures.csv',index=False)
    coverage=avail.groupby(['source','country','en_zone','family']).agg(total_units=('u','size'),available=('available','sum'),common_available=('common_available','sum')).reset_index()
    coverage.to_csv(out/'availability.csv',index=False)
    proof=dict(complete=True,protocol='spatial',families=list(FAMILIES),eligible_units=len(units),complete_units=spread.u.nunique(),locations=local.location_id.nunique(),countries=records.country.nunique(),environmental_zones=local.en_zone.nunique(),
        estimand='Fractional Tmax >=30 deg C days during simulated R1-R3; identical common-finite units under five spatial-test models, averaged within archived location then equally across locations',
        interpretation='Model disagreement under historical weather, not exposure MAE or validation against observed crop exposure',
        median_location_range_d=local.range_d.median(),percentile90_location_range_d=local.range_d.quantile(.9),zero_range_locations=int(local.range_d.lt(1e-10).sum()),
        source_sha256={str(p):sha(p) for p in [*paths,Path(__file__)]},output_sha256={p.name:sha(p) for p in out.iterdir() if p.suffix in ['.csv','.gz']})
    (out/'verification.json').write_text(json.dumps(proof,indent=2)+'\n');return proof

def evidence(out=OUT):
    out=resolve_legacy_path(out);p=json.loads((out/'verification.json').read_text());assert p['complete']
    assert all(verify_recorded_hash(x, h) for x,h in p['source_sha256'].items())
    assert all(verify_recorded_hash(out / x, h) for x,h in p['output_sha256'].items())
    return p

if __name__=='__main__':print(json.dumps(build(),indent=2))
