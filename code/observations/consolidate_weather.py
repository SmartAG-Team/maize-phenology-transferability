"""Consolidate daily forcing; acquire unrequested historical days from ERA5-Land."""
import argparse
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone
import hashlib
import io
import json
from pathlib import Path
import time
from zipfile import ZipFile,ZIP_STORED
import shutil

import h5py
import numpy as np
import pandas as pd

from data_paths import ROOT,WEATHER,PHEN_OB,CURRENT_RELEASE
from simulation.common.weather_store import create_store,store_path,strings,source_receipts

OLD=WEATHER/CURRENT_RELEASE
CLIMATE=ROOT/'data/raw/nex_gddp_cmip6_20261030'
COLLECTION='ECMWF/ERA5_LAND/DAILY_AGGR'
BANDS=['temperature_2m_min','temperature_2m_max']
TRANSFORM=[.1,0,-180.05,0,-.1,90.05]


def sha(path):
    if not Path(path).is_file():
        from simulation.provenance import sha as recorded_sha
        return recorded_sha(path)
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


@contextmanager
def open_original(path):
    if Path(path).is_file():
        with np.load(path,allow_pickle=False) as z:yield z
    else:
        from simulation.provenance import recorded_bytes
        with np.load(io.BytesIO(recorded_bytes(path)),allow_pickle=False) as z:yield z


def original_paths(folder):
    paths=sorted(Path(folder).glob('*.npz'))
    if paths:return paths
    from simulation.provenance import _weather_index
    index=_weather_index()
    if index is None:raise FileNotFoundError(folder)
    relative=Path(folder).relative_to(ROOT)
    return [ROOT/name for name in sorted(index['files']) if Path(name).parent==relative and name.endswith('.npz')]


def original_receipt(path):
    from simulation.provenance import recorded_bytes
    return json.loads(recorded_bytes(Path(path).with_suffix('.json')))


def site_mapping():
    from simulation.common.shared_data import site_identifiers
    units=pd.read_csv(PHEN_OB/CURRENT_RELEASE/'units.csv.gz')
    units['site_id']=site_identifiers(units.rename(columns={'latitude':'lat','longitude':'lon'}))
    sites=units[['site_id','weather_cell','source','latitude','longitude']].rename(columns={'latitude':'lat','longitude':'lon'}).drop_duplicates()
    if sites.site_id.duplicated().any():raise ValueError('Conflicting site-to-weather relationships')
    return units,sites.sort_values('site_id').reset_index(drop=True)


def build_historical():
    target=store_path('historical')
    if target.exists():return target
    units,sites=site_mapping();cells=np.array(sorted(sites.weather_cell.unique()))
    files=original_paths(OLD/'daily')
    with open_original(files[-1]) as z:last=int(z['dates'][-1])
    first=np.datetime64(f'{int(units.year.min())}-01-01').astype('int64')
    dates=np.arange(first,last+1).astype('datetime64[D]')
    values=np.full((len(cells),len(dates),2),np.nan,np.float32);index=pd.Index(cells);receipts={}
    for path in files:
        receipt=original_receipt(path)
        if sha(path)!=receipt['npz_sha256']:raise ValueError('Changed historical source: '+path.name)
        receipts[path.stem]=receipt
        with open_original(path) as z:
            at=index.get_indexer(z['cells']);good=at>=0;v=z['temperature'][good].copy();v[~z['valid'][good]]=np.nan
            positions=z['dates']-first
            values[at[good,None],positions[None,:]]=v
    temporary=target.with_suffix('.part.h5')
    create_store(temporary,kind='historical',dates=dates,cells=cells,temperature=values,receipts=receipts,sites=sites)
    with h5py.File(temporary,'r+') as f:
        f.attrs.update(collection=COLLECTION,original_daily_values_preserved=True,
            primary_period='1981-01-01/2025-12-31',continuation='2026 days required by the existing 367-day planting windows',
            frozen_native_inputs_sha256=sha(OLD/'native_inputs.npz'))
        group=f.create_group('frozen_inputs')
        with open_original(OLD/'native_inputs.npz') as z:
            for name in ['raw','lengths','context']:
                value=z[name];group.create_dataset(name,data=value,compression='gzip',compression_opts=1,shuffle=True,fletcher32=True)
                group[name].attrs['array_sha256']=hashlib.sha256(value.tobytes()).hexdigest()
        strings(group,'unit_id',units.unit)
        f.create_dataset('gap_fill_receipts_json',shape=(0,),maxshape=(None,),dtype=h5py.string_dtype('utf-8'))
    temporary.replace(target)
    print(json.dumps(dict(step='historical_store_created',cells=len(cells),days=len(dates),missing_cell_days=int((~np.isfinite(values).all(axis=2)).sum()))),flush=True)
    return target


def build_climate(kind):
    from simulation.common.climate import GCMS,SCENARIOS
    target=store_path(kind)
    if target.exists():return target
    first,last=(1995,2015) if kind=='baseline' else (2041,2061)
    dates=pd.date_range(f'{first}-01-01',f'{last}-12-31').values.astype('datetime64[D]')
    scenarios=() if kind=='baseline' else SCENARIOS
    provider='historical' if kind=='baseline' else SCENARIOS[0]
    with open_original(CLIMATE/f'{GCMS[0]}_{provider}_{first}.npz') as z:cells=z['cells']
    prefix=(len(GCMS),)+((len(SCENARIOS),) if kind=='ssp' else ())
    values=np.full(prefix+(len(cells),len(dates),2),np.nan,np.float32);receipts={}
    for g,gcm in enumerate(GCMS):
        for s,scenario in enumerate(SCENARIOS if kind=='ssp' else ['historical']):
            for year in range(first,last+1):
                provider='ssp245' if kind=='baseline' and year==2015 else scenario
                stem=f'{gcm}_{provider}_{year}';path=CLIMATE/(stem+'.npz')
                receipt=original_receipt(path)
                if sha(path)!=receipt['sha256']:raise ValueError('Changed climate source: '+stem)
                with open_original(path) as z:
                    if not np.array_equal(cells,z['cells']):raise ValueError('Climate cell axes differ')
                    d=z['dates'].astype('datetime64[D]');at=np.searchsorted(dates,d)
                    if not np.array_equal(dates[at],d):raise ValueError('Climate date axes differ')
                    a=(g,s) if kind=='ssp' else (g,)
                    values[a+(slice(None),slice(int(at[0]),int(at[-1])+1),slice(None))]=z['temperature_C']
                receipts[stem]=receipt
    if not np.isfinite(values).all():raise ValueError('Incomplete climate temperatures')
    _,sites=site_mapping()
    climate_sites=pd.read_csv(ROOT/'data/simulation_results/iowa_ssp_20261030/sites.csv')
    sites['weather_cell']=sites.weather_cell.map(climate_sites.set_index('weather_cell').gddp_cell)
    temporary=target.with_suffix('.part.h5')
    create_store(temporary,kind=kind,dates=dates,cells=cells,temperature=values,receipts=receipts,sites=sites,gcms=GCMS,scenarios=scenarios)
    with h5py.File(temporary,'r+') as f:
        f.attrs.update(collection='NASA/GDDP-CMIP6',original_extrema_preserved=True,
            primary_period=('1995-01-01/2014-12-31' if kind=='baseline' else '2041-01-01/2060-12-31'))
        f.attrs['continuation']=('2015 uses SSP2-4.5; these days are not historical experiment data' if kind=='baseline' else '2061 continues the same SSP pathway')
        if kind=='baseline':strings(f,'provider_scenario_by_date',np.where(dates<np.datetime64('2015-01-01'),'historical','ssp245'))
    temporary.replace(target)
    print(json.dumps(dict(step=kind+'_store_created',shape=values.shape,days=len(dates))),flush=True)
    return target


def _acquire(job):
    import ee
    year,cells,start,end=job
    c=ee.ImageCollection(COLLECTION).filterDate(start,end).sort('system:time_start').select(BANDS)
    expected=pd.date_range(start,pd.Timestamp(end)-pd.Timedelta(days=1)).values.astype('datetime64[D]')
    metadata=ee.Dictionary(dict(days=c.size(),dates=c.aggregate_array('system:time_start'))).getInfo()
    if metadata['days']!=len(expected) or not np.array_equal(pd.to_datetime(metadata['dates'],unit='ms').values.astype('datetime64[D]'),expected):
        raise ValueError('Incomplete provider calendar')
    points=ee.FeatureCollection([ee.Feature(ee.Geometry.Point([-180+int(cell.split('_')[0])*.1,90-int(cell.split('_')[1])*.1]),{'weather_cell':cell}) for cell in cells])
    result=c.toArray().rename('temperature_k').sampleRegions(collection=points,
        projection=ee.Projection('EPSG:4326',TRANSFORM),tileScale=8,geometries=False).getInfo()
    records={r['properties']['weather_cell']:np.asarray(r['properties']['temperature_k'],np.float32) for r in result['features']}
    if len(records)!=len(cells) or len(records)!=len(result['features']):raise ValueError('Provider returned missing or repeated cells')
    kelvin=np.stack([records[cell] for cell in cells]);temperature=(kelvin.astype(np.float64)-273.15).astype(np.float32)
    if temperature.shape!=(len(cells),len(expected),2) or not np.isfinite(temperature).all():raise ValueError('Incomplete acquired daily temperatures')
    if temperature.min() < -80 or temperature.max()>65 or (temperature[:,:,0]>temperature[:,:,1]).any():raise ValueError('Invalid acquired temperature extremes')
    receipt=dict(collection=COLLECTION,bands=BANDS,year=year,start_date=start,end_date_exclusive=end,
        cells=cells,dates_count=len(expected),projection_transform=TRANSFORM,source_units='K',units='degree_Celsius',
        conversion='Kelvin to Celsius in float64, stored as float32',source_array_sha256=hashlib.sha256(kelvin.tobytes()).hexdigest(),
        temperature_array_sha256=hashlib.sha256(temperature.tobytes()).hexdigest(),retrieved_utc=datetime.now(timezone.utc).isoformat())
    return job,temperature,receipt


def fill_historical(workers=6,chunk=400):
    path=store_path('historical');jobs=[]
    with h5py.File(path,'r') as f:
        if f.attrs.get('complete'):
            from simulation.common.weather_store import WEATHER_MANIFEST,verify_store
            if WEATHER_MANIFEST.exists():verify_store(path)
            print(json.dumps(dict(step='complete_historical_store_reused')),flush=True);return
        cells=f['weather_cell'].asstr()[:];dates=f['date'][:].astype('datetime64[D]');years=pd.DatetimeIndex(dates).year
        for year in np.unique(years):
            at=np.flatnonzero(years==year);block=f['temperature_C'][:,int(at[0]):int(at[-1])+1,:]
            missing=cells[~np.isfinite(block).all(axis=(1,2))]
            for first in range(0,len(missing),chunk):
                jobs.append((int(year),missing[first:first+chunk].tolist(),str(dates[at[0]]),str(dates[at[-1]]+np.timedelta64(1,'D'))))
    print(json.dumps(dict(step='historical_acquisition_started',requests=len(jobs),workers=workers)),flush=True)
    import ee
    ee.Initialize(project='ee-gangzhaomodel');ee.data.setDeadline(180000);ee.data.setMaxRetries(1)
    def retry(job):
        for attempt in range(3):
            try:return _acquire(job)
            except Exception:
                if attempt==2:raise
                time.sleep(2*(attempt+1))
    added=0;failures=[]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(retry,job):job for job in jobs}
        with h5py.File(path,'r+') as f:
            index=pd.Index(cells)
            for done,future in enumerate(as_completed(futures),1):
                try:job,new,receipt=future.result()
                except Exception as error:
                    failures.append(dict(year=futures[future][0],error=str(error)))
                    print(json.dumps(dict(step='acquisition_failed',**failures[-1])),flush=True);continue
                year,names,start,end=job;at=index.get_indexer(names);order=np.argsort(at);at=at[order];new=new[order]
                i=int((np.datetime64(start)-dates[0]).astype(int));j=i+new.shape[1]
                old=f['temperature_C'][at,i:j,:];mask=~np.isfinite(old).all(axis=2)
                # Existing model forcing is immutable even if a provider has since revised it.
                combined=np.where(mask[:,:,None],new,old)
                f['temperature_C'][at,i:j,:]=combined;f['meanT'][at,i:j]=combined.mean(axis=2,dtype=np.float32)
                added+=int(mask.sum());receipt['new_cell_days']=int(mask.sum())
                r=f['gap_fill_receipts_json'];r.resize((len(r)+1,));r[-1]=json.dumps(receipt,separators=(',',':'));f.flush()
                print(json.dumps(dict(step='historical_gap_filled',completed=done,total=len(jobs),year=year,new_cell_days=int(mask.sum()))),flush=True)
            missing=0
            for start in range(0,len(dates),366):missing+=int((~np.isfinite(f['temperature_C'][:,start:start+366,:]).all(axis=2)).sum())
            f.attrs.update(complete=(missing==0),missing_cell_days=missing,new_daily_cell_records=added,
                missing_value_policy='Acquired from the same ERA5-Land grid; existing finite values unchanged; no interpolation')
    if failures or missing:raise RuntimeError(f'Historical acquisition incomplete: {missing} missing cell-days; {failures}')
    print(json.dumps(dict(step='historical_acquisition_complete',added_cell_days=added,missing=missing)),flush=True)


def verify_stores():
    """Compare all original forcing arrays and model days before retiring source files."""
    units,sites=site_mapping();report=dict(complete=False,files={},original_climate_years_verified=0,
        original_historical_cell_days_verified=0,model_weather_days_verified=0)
    native=OLD/'native_inputs.npz'
    with open_original(native) as z:original={key:z[key] for key in ['raw','lengths','context']}
    with h5py.File(store_path('historical'),'r') as f:
        if not f.attrs['complete']:raise ValueError('Historical acquisition is incomplete')
        days=f['date'][:];cells=f['weather_cell'].asstr()[:];index=pd.Index(cells)
        unit_index=index.get_indexer(units.weather_cell)
        sow=pd.to_datetime(units.sowing_date).values.astype('datetime64[D]').astype('int64')
        calendar=sow[:,None]+np.arange(original['raw'].shape[1])[None,:]
        for key,value in original.items():np.testing.assert_array_equal(f['frozen_inputs'][key][:],value)
        for path in [OLD/'daily'/(year+'.npz') for year in sorted(source_receipts(f))]:
            year=int(path.stem);start=np.datetime64(f'{year}-01-01').astype('int64');at=np.flatnonzero(pd.DatetimeIndex(days.astype('datetime64[D]')).year==year)
            temperatures=f['temperature_C'][:,int(at[0]):int(at[-1])+1,:]
            if not np.isfinite(temperatures).all():raise ValueError('Missing daily historical temperatures')
            np.testing.assert_array_equal(f['meanT'][:,int(at[0]):int(at[-1])+1],temperatures.mean(axis=2,dtype=np.float32))
            with open_original(path) as z:
                selected=index.get_indexer(z['cells']);present=selected>=0;old=z['temperature'][present]
                good=z['valid'][present]&np.isfinite(old).all(axis=2)
                np.testing.assert_array_equal(temperatures[selected[present]][good],old[good])
                report['original_historical_cell_days_verified']+=int(good.sum())
            row,col=np.where((calendar>=days[at[0]])&(calendar<=days[at[-1]])&(np.arange(calendar.shape[1])[None,:]<original['lengths'][:,None]))
            np.testing.assert_array_equal(temperatures[unit_index[row],calendar[row,col]-start],original['raw'][row,col,:2])
            report['model_weather_days_verified']+=len(row)
        if report['model_weather_days_verified']!=int(original['lengths'].sum()):raise ValueError('Not all fitted-model days were checked')
        expected=pd.read_csv(PHEN_OB/'site.csv').site_id
        np.testing.assert_array_equal(f['sites/site_id'].asstr()[:],expected)
        report.update(sites=len(sites),historical_cells=len(cells),historical_days=len(days),
            historical_cell_day_records=len(cells)*len(days),historical_site_day_records=len(sites)*len(days),
            historical_added_cell_day_records=int(f.attrs['new_daily_cell_records']))
    for kind in ['baseline','ssp']:
        with h5py.File(store_path(kind),'r') as f:
            if not f.attrs['complete']:raise ValueError('Incomplete climate store')
            dates=f['date'][:].astype('datetime64[D]')
            if not np.all(np.diff(dates)==np.timedelta64(1,'D')):raise ValueError('Nonconsecutive climate days')
            receipts=source_receipts(f);gcms=f['gcm'].asstr()[:].tolist();scenarios=f['scenario'].asstr()[:].tolist() if kind=='ssp' else []
            from simulation.common.weather_store import _year_selection
            for key,receipt in receipts.items():
                gcm,scenario,year=key.rsplit('_',2);year=int(year);path=CLIMATE/(key+'.npz')
                if sha(path)!=receipt['sha256']:raise ValueError('Original climate file checksum differs')
                d,selection,_=_year_selection(f,year,gcm,scenario);actual=f['temperature_C'][selection]
                with open_original(path) as z:
                    np.testing.assert_array_equal(d,z['dates']);np.testing.assert_array_equal(actual,z['temperature_C'])
                    np.testing.assert_array_equal(f['weather_cell'].asstr()[:],z['cells'])
                np.testing.assert_array_equal(f['meanT'][selection[:-1]],actual.mean(axis=-1,dtype=np.float32))
                report['original_climate_years_verified']+=1
            np.testing.assert_array_equal(f['sites/site_id'].asstr()[:],pd.read_csv(PHEN_OB/'site.csv').site_id)
    for kind in ['historical','baseline','ssp']:
        path=store_path(kind)
        with h5py.File(path,'r') as f:
            report['files'][kind]=dict(path=str(path.relative_to(ROOT)),bytes=path.stat().st_size,sha256=sha(path),
                first_date=f.attrs['first_date'],last_date=f.attrs['last_date'],days=len(f['date']),
                temperature_shape=list(f['temperature_C'].shape),primary_period=f.attrs['primary_period'],continuation=f.attrs['continuation'])
    report.update(complete=True,original_native_cache_sha256=sha(native),schema='maize_weather_manifest_v1',
        original_provider_values_unchanged=True,all_weather_days_finite=True,
        historical_collection=COLLECTION,climate_collection='NASA/GDDP-CMIP6',
        historical_original_values='Existing finite source values preserved; only previously absent cell-days acquired',
        temperature_units='degree_Celsius',date_units='days since 1970-01-01',
        original_archive='data/other/provenance/weather_consolidation_20261101/source.zip')
    (ROOT/'data/other/weather_manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)
    return report


def archive_sources():
    """Retain and verify exact original payloads before deleting the fragmented working files."""
    destination=ROOT/'data/other/provenance/weather_consolidation_20261101'
    proof=json.loads((ROOT/'data/other/weather_manifest.json').read_text())
    if not proof.get('complete'):raise ValueError('Verified consolidated weather is required before archival')
    for row in proof['files'].values():
        if sha(ROOT/row['path'])!=row['sha256']:raise ValueError('Consolidated weather changed before archival')
    destination.mkdir(parents=True,exist_ok=True);target=destination/'source.zip';index_path=destination/'index.json'
    if index_path.exists():raise FileExistsError('Original weather archive already exists')
    files=sorted([p for folder in [OLD,CLIMATE] for p in folder.rglob('*') if p.is_file()]+[WEATHER/'weather.csv.gz',ROOT/'data/other/shared_data_manifest.json'])
    hashes={str(p.relative_to(ROOT)):sha(p) for p in files};temporary=target.with_suffix('.part.zip')
    with ZipFile(temporary,'w',ZIP_STORED,allowZip64=True) as z:
        for p in files:z.write(p,str(p.relative_to(ROOT)))
    with ZipFile(temporary) as z:
        for relative,digest in hashes.items():
            with z.open(relative) as stream:
                if hashlib.file_digest(stream,'sha256').hexdigest()!=digest:raise ValueError('Original archived weather differs: '+relative)
    temporary.replace(target)
    index=dict(complete=True,archive=target.name,archive_sha256=sha(target),files=hashes,
        archived_files=len(files),original_bytes=sum(p.stat().st_size for p in files),
        all_members_verified_before_removal=True,original_paths_retained=True)
    index_path.write_text(json.dumps(index,indent=2)+'\n')
    for p in files:
        if sha(p)!=hashes[str(p.relative_to(ROOT))]:raise ValueError('Source changed before removal')
    shutil.rmtree(OLD);shutil.rmtree(CLIMATE);(WEATHER/'weather.csv.gz').unlink()
    from simulation import provenance
    provenance._weather_index.cache_clear();provenance.archived_digest.cache_clear()
    (destination/'README.md').write_text('Original annual weather, climate arrays, receipts and the superseded shared CSV are retained byte-for-byte in source.zip. index.json records every original path and SHA-256. The active daily files are data/weather/historical.h5, baseline.h5 and ssp.h5. simulation.provenance verifies historical references directly from this archive without extraction.\n')
    return index


def activate_shared_manifest():
    path=ROOT/'data/other/shared_data_manifest.json';shared=json.loads(path.read_text())
    weather=json.loads((ROOT/'data/other/weather_manifest.json').read_text())
    if not weather['complete']:raise ValueError('Continuous daily weather has not passed verification')
    shared.update(schema='maize_shared_tables_v2',weather_rows=weather['historical_site_day_records'],
        historical_weather_cell_days=weather['historical_cell_day_records'],
        first_weather_date=weather['files']['historical']['first_date'],last_weather_date=weather['files']['historical']['last_date'],
        weather_storage='Three continuous, compressed HDF5 stores; weather_cell axes link to the common site table through sites/weather_index',
        weather_manifest='data/other/weather_manifest.json',native_input_cache='data/weather/historical.h5:frozen_inputs',
        temperature_range='Original minimum/maximum temperatures, daily means and the verified fitted-model cache are retained in historical.h5')
    shared['files']['weather']=weather['files']['historical']
    shared['climate_files']={key:weather['files'][key] for key in ['baseline','ssp']}
    path.write_text(json.dumps(shared,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--historical',action='store_true');parser.add_argument('--climate',action='store_true')
    parser.add_argument('--fill',action='store_true');parser.add_argument('--workers',type=int,default=6)
    parser.add_argument('--verify',action='store_true');parser.add_argument('--archive',action='store_true')
    args=parser.parse_args()
    if args.historical:build_historical()
    if args.climate:build_climate('baseline');build_climate('ssp')
    if args.fill:fill_historical(args.workers)
    if args.verify:verify_stores()
    if args.archive:archive_sources();activate_shared_manifest()
