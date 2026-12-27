"""Three shared, daily weather stores with explicit calendars and source identities."""
from contextlib import contextmanager
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from data_paths import (ROOT, OTHER, WEATHER, PHEN_OB, CURRENT_RELEASE, SIMULATION_RESULTS,
    resolve_legacy_path,release_directory,weather_directory,observation_directory)

SCHEMA='maize_daily_weather_v1'
WEATHER_MANIFEST=OTHER/'weather_manifest.json'


@lru_cache(maxsize=16)
def _verify_digest(path,size,modified,expected):
    with Path(path).open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
    if digest!=expected:raise ValueError('Consolidated weather checksum differs: '+str(path))


def verify_store(path):
    path=Path(path).resolve();canonical=path in [store_path(kind).resolve() for kind in ['historical','baseline','ssp']]
    if WEATHER_MANIFEST.exists():
        manifest=json.loads(WEATHER_MANIFEST.read_text())
        for row in manifest['files'].values():
            recorded=Path(row['path']);recorded=recorded if recorded.is_absolute() else ROOT/recorded
            if recorded.resolve()==path:
                stat=path.stat();_verify_digest(str(path),stat.st_size,stat.st_mtime_ns,row['sha256']);return
    if canonical:raise ValueError('Consolidated weather has not completed external checksum verification')


def store_path(kind, folder=WEATHER):
    if kind not in ('historical','baseline','ssp'):raise ValueError('Unknown weather store')
    return Path(folder)/(kind+'.h5')


def historical_path(base):
    """Select this dataset's daily store, without borrowing weather for unrelated data."""
    base=release_directory(base)
    if (base==SIMULATION_RESULTS/CURRENT_RELEASE or
            observation_directory(base).resolve()==PHEN_OB/CURRENT_RELEASE):
        return store_path('historical')
    local=weather_directory(base)/'historical.h5'
    return local if local.is_file() else None


def historical_year(base,year):
    """Common daily historical reader; explicit external annual archives remain supported."""
    path=historical_path(base)
    if path is not None:
        dates,temperature,cells,digest=read_year(path,year)
        return dict(dates=dates.astype('int64'),temperature=temperature,cells=cells,
            valid=np.isfinite(temperature).all(axis=2),digest=digest,path=path)
    path=weather_directory(base)/'daily'/f'{int(year)}.npz'
    receipt=json.loads(path.with_suffix('.json').read_text())
    from simulation.provenance import sha
    digest=sha(path)
    if digest!=receipt['npz_sha256']:raise ValueError('Changed daily weather source: '+str(path))
    with np.load(path,allow_pickle=False) as z:
        values={name:z[name] for name in ['dates','temperature','cells','valid']}
    return dict(**values,digest=digest,path=path)


def strings(group,name,values):
    return group.create_dataset(name,data=np.asarray(values,dtype=object),dtype=h5py.string_dtype('utf-8'))


def create_store(path, *, kind, dates, cells, temperature, receipts, sites=None, gcms=(), scenarios=()):
    """Write one daily array without changing provider values or reordering extrema."""
    dates=np.asarray(dates,dtype='datetime64[D]').astype('int64')
    if not len(dates) or not np.all(np.diff(dates)==1):raise ValueError('Unique consecutive daily dates required')
    cells=np.asarray(cells,dtype=str)
    if len(set(cells))!=len(cells):raise ValueError('Unique weather cells required')
    prefix=(() if kind=='historical' else (len(gcms),))
    if kind=='ssp':prefix+=(len(scenarios),)
    expected=prefix+(len(cells),len(dates),2)
    values=np.asarray(temperature,dtype=np.float32)
    if values.shape!=expected:raise ValueError('Weather dimensions differ from the declared axes')
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with h5py.File(path,'w') as f:
        f.attrs.update(schema=SCHEMA,kind=kind,units='degree_Celsius',
            first_date=str(dates[0].astype('datetime64[D]')),last_date=str(dates[-1].astype('datetime64[D]')),
            calendar='proleptic_gregorian',day_basis='UTC calendar day',complete=False)
        date=f.create_dataset('date',data=dates.astype('int32'));date.attrs.update(units='days since 1970-01-01',calendar='proleptic_gregorian')
        strings(f,'weather_cell',cells)
        if gcms:strings(f,'gcm',gcms)
        if scenarios:strings(f,'scenario',scenarios)
        chunks=(1,)*len(prefix)+(min(8,len(cells)),min(366,len(dates)),2)
        temperature=f.create_dataset('temperature_C',data=values,chunks=chunks,compression='gzip',compression_opts=1,shuffle=True,fletcher32=True)
        temperature.attrs.update(units='degree_Celsius',channels='Tmin,Tmax',
            dimensions=','.join((['gcm'] if gcms else [])+(['scenario'] if scenarios else [])+['weather_cell','date','extreme']))
        mean=f.create_dataset('meanT',data=values.mean(axis=-1,dtype=np.float32),
            chunks=chunks[:-1],compression='gzip',compression_opts=1,shuffle=True,fletcher32=True)
        mean.attrs.update(units='degree_Celsius',definition='Arithmetic mean of original daily minimum and maximum temperatures')
        strings(f,'source_receipts_json',[json.dumps(receipts,separators=(',',':'))])
        if sites is not None:
            if sites.site_id.duplicated().any():raise ValueError('Unique site identifiers required')
            index=pd.Index(cells).get_indexer(sites.weather_cell)
            if (index<0).any():raise ValueError('Site lacks its weather cell')
            group=f.create_group('sites');strings(group,'site_id',sites.site_id)
            group.create_dataset('weather_index',data=index)
            for col in ['source','lat','lon']:
                if col in sites:
                    if col=='source':strings(group,col,sites[col].astype(str))
                    else:group.create_dataset(col,data=sites[col].to_numpy(float))
        f.attrs['complete']=bool(np.isfinite(values).all())
    return path


def source_receipts(store):
    return json.loads(store['source_receipts_json'].asstr()[0])


def _year_selection(store,year,gcm=None,scenario=None):
    if store.attrs.get('schema')!=SCHEMA:raise ValueError('Unsupported weather schema')
    if not store.attrs.get('complete'):raise ValueError('Incomplete daily weather store')
    days=store['date'][:].astype('datetime64[D]')
    if not np.all(np.diff(days)==np.timedelta64(1,'D')):raise ValueError('Nonconsecutive weather calendar')
    start=np.datetime64(f'{int(year)}-01-01');end=np.datetime64(f'{int(year)+1}-01-01')
    at=np.flatnonzero((days>=start)&(days<end))
    if not len(at):raise ValueError('Requested year is not covered by the weather store')
    selection=[];key=str(year);kind=store.attrs['kind']
    if kind!='historical':
        names=store['gcm'].asstr()[:].tolist()
        if gcm not in names:raise ValueError('Unknown climate model')
        selection.append(names.index(gcm));key=f'{gcm}_{scenario}_{year}'
    if kind=='ssp':
        pathways=store['scenario'].asstr()[:].tolist()
        if scenario not in pathways:raise ValueError('Unknown climate scenario')
        selection.append(pathways.index(scenario))
    if kind=='baseline':
        actual='ssp245' if int(year)==2015 else 'historical'
        if scenario!=actual:raise ValueError('Baseline continuation scenario differs from its provider')
    selection.extend([slice(None),slice(int(at[0]),int(at[-1])+1),slice(None)])
    return days[at],tuple(selection),key


def read_year(path,year, *, gcm=None,scenario=None):
    verify_store(path)
    with h5py.File(path,'r') as f:
        dates,selection,key=_year_selection(f,year,gcm,scenario)
        receipt=source_receipts(f)[key]
        digest=receipt.get('sha256',receipt.get('npz_sha256'))
        return dates,f['temperature_C'][selection],f['weather_cell'].asstr()[:],digest


@contextmanager
def open_native_inputs(path):
    """Read the single frozen input cache, now inside historical.h5; external NPZs remain valid."""
    path=resolve_legacy_path(path)
    current=[folder/CURRENT_RELEASE/'native_inputs.npz' for folder in [WEATHER,PHEN_OB]]
    if not path.is_file() and path in current and store_path('historical').is_file():
        verify_store(store_path('historical'))
        with h5py.File(store_path('historical'),'r') as f:
            if f.attrs.get('schema')!=SCHEMA:raise ValueError('Unsupported weather schema')
            if not f.attrs.get('complete'):raise ValueError('Incomplete daily weather store')
            values={name:f['frozen_inputs'][name][:] for name in ['raw','lengths','context']}
            for name,value in values.items():
                if hashlib.sha256(value.tobytes()).hexdigest()!=f['frozen_inputs'][name].attrs['array_sha256']:
                    raise ValueError('Frozen weather cache checksum differs: '+name)
        yield values
    else:
        with np.load(path,allow_pickle=False) as arrays:yield arrays


def climate_receipt(gcm,scenario,year,folder=WEATHER):
    kind='baseline' if scenario=='historical' or (scenario=='ssp245' and int(year)==2015) else 'ssp'
    path=store_path(kind,folder);verify_store(path)
    with h5py.File(path,'r') as f:
        _year_selection(f,year,gcm,scenario)
        return source_receipts(f)[f'{gcm}_{scenario}_{year}']
