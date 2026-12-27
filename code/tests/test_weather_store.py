"""Continuous calendars and source identity survive weather consolidation."""
from pathlib import Path
import numpy as np
import pandas as pd
import pytest


def test_daily_store_keeps_leap_day_values_and_site_links(tmp_path):
    from simulation.common.weather_store import create_store, read_year
    dates=pd.date_range('2020-01-01','2021-12-31').values.astype('datetime64[D]')
    temperature=np.arange(2*len(dates)*2,dtype=np.float32).reshape(2,len(dates),2)/100
    sites=pd.DataFrame(dict(site_id=['a','b','c'],weather_cell=['x','y','x'],source=['DWD','C2D2','DWD'],lat=[50.,51.,50.],lon=[8.,9.,8.]))
    target=tmp_path/'historical.h5'
    create_store(target,kind='historical',dates=dates,cells=['x','y'],temperature=temperature,
        sites=sites,receipts={'2020':{'sha256':'source-2020'},'2021':{'sha256':'source-2021'}})
    d,t,c,digest=read_year(target,2020)
    assert len(d)==366 and str(d[59])=='2020-02-29' and digest=='source-2020'
    np.testing.assert_array_equal(t,temperature[:,:366]);np.testing.assert_array_equal(c,['x','y'])
    import h5py
    with h5py.File(target) as store:
        np.testing.assert_array_equal(store['meanT'][:],temperature.mean(axis=-1,dtype=np.float32))
        np.testing.assert_array_equal(store['sites/weather_index'][:],[0,1,0])
        assert store['temperature_C'].attrs['units']=='degree_Celsius'


@pytest.mark.parametrize('offsets',[[0,2],[0,0],[1,0]])
def test_store_rejects_missing_or_repeated_calendar_days(tmp_path,offsets):
    from simulation.common.weather_store import create_store
    days=np.datetime64('2020-01-01')+np.array(offsets).astype('timedelta64[D]')
    with pytest.raises(ValueError,match='consecutive'):
        create_store(tmp_path/'bad.h5',kind='historical',dates=days,cells=['x'],
            temperature=np.zeros((1,2,2),np.float32),receipts={})


def test_climate_store_keeps_gcm_scenario_and_provider_digest(tmp_path):
    from simulation.common.weather_store import create_store,read_year
    dates=pd.date_range('2041-01-01','2042-12-31').values.astype('datetime64[D]')
    values=np.arange(2*2*1*len(dates)*2,dtype=np.float32).reshape(2,2,1,len(dates),2)
    receipts={f'{g}_{s}_{y}':{'sha256':f'{g}:{s}:{y}'} for g in ['g1','g2'] for s in ['ssp245','ssp585'] for y in [2041,2042]}
    path=tmp_path/'ssp.h5'
    create_store(path,kind='ssp',dates=dates,cells=['x'],temperature=values,
        gcms=['g1','g2'],scenarios=['ssp245','ssp585'],receipts=receipts)
    d,t,c,digest=read_year(path,2042,gcm='g2',scenario='ssp585')
    np.testing.assert_array_equal(t,values[1,1,:,365:]);assert digest=='g2:ssp585:2042'
    with pytest.raises(ValueError,match='scenario'):
        read_year(path,2042,gcm='g2',scenario='ssp126')
    with pytest.raises(ValueError,match='covered'):
        read_year(path,2040,gcm='g2',scenario='ssp585')


def test_modified_daily_values_are_rejected_after_an_initial_verified_read(tmp_path,monkeypatch):
    from simulation.common import weather_store as module
    import hashlib,json,h5py
    path=tmp_path/'historical.h5';days=pd.date_range('2020-01-01','2020-12-31').values
    module.create_store(path,kind='historical',dates=days,cells=['x'],
        temperature=np.zeros((1,366,2),np.float32),receipts={'2020':{'sha256':'original'}})
    manifest=tmp_path/'weather_manifest.json'
    manifest.write_text(json.dumps({'files':{'historical':{'path':str(path),
        'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}}}))
    monkeypatch.setattr(module,'WEATHER_MANIFEST',manifest,raising=False)
    module.read_year(path,2020)
    with h5py.File(path,'r+') as f:f['temperature_C'][0,0,0]=9.
    with pytest.raises(ValueError,match='checksum'):
        module.read_year(path,2020)


def test_baseline_continuation_retains_its_actual_scenario(tmp_path):
    from simulation.common.weather_store import create_store,read_year
    days=pd.date_range('2014-01-01','2015-12-31').values
    path=tmp_path/'baseline.h5'
    create_store(path,kind='baseline',dates=days,cells=['x'],gcms=['g'],
        temperature=np.zeros((1,1,len(days),2),np.float32),
        receipts={'g_historical_2014':{'sha256':'h'},'g_ssp245_2015':{'sha256':'c'}})
    assert read_year(path,2015,gcm='g',scenario='ssp245')[3]=='c'
    with pytest.raises(ValueError,match='scenario'):
        read_year(path,2015,gcm='g',scenario='historical')


def test_incomplete_store_cannot_be_used_as_daily_weather(tmp_path):
    from simulation.common.weather_store import create_store,read_year
    path=tmp_path/'historical.h5';days=pd.date_range('2020-01-01','2020-12-31').values
    values=np.zeros((1,366,2),np.float32);values[0,30]=np.nan
    create_store(path,kind='historical',dates=days,cells=['x'],temperature=values,receipts={'2020':{'sha256':'source'}})
    with pytest.raises(ValueError,match='Incomplete'):read_year(path,2020)


def test_original_weather_metadata_remains_verifiable_after_current_version_changes(tmp_path,monkeypatch):
    from simulation import provenance
    from zipfile import ZipFile
    import hashlib,json
    relative='data/other/weather_metadata.json';old=b'original metadata';digest=hashlib.sha256(old).hexdigest()
    current=tmp_path/relative;current.parent.mkdir(parents=True);current.write_bytes(b'new metadata')
    folder=tmp_path/'archive';folder.mkdir();archive=folder/'source.zip'
    with ZipFile(archive,'w') as z:z.writestr(relative,old)
    (folder/'index.json').write_text(json.dumps(dict(archive=archive.name,
        archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),files={relative:digest})))
    monkeypatch.setattr(provenance,'ROOT',tmp_path);monkeypatch.setattr(provenance,'WEATHER_ARCHIVE',folder)
    provenance._weather_index.cache_clear();provenance.archived_digest.cache_clear()
    try:assert provenance.verify_recorded_hash(current,digest)
    finally:
        provenance._weather_index.cache_clear();provenance.archived_digest.cache_clear()


def test_archived_annual_input_listing_excludes_old_download_chunks(tmp_path,monkeypatch):
    from observations import consolidate_weather as module
    from simulation import provenance
    prefix='data/weather/release/daily'
    names=[prefix+'/1981.npz',prefix+'/1982.npz',prefix+'/remote/1981.npz',prefix+'/remote/chunks/1981_c000.npz']
    monkeypatch.setattr(module,'ROOT',tmp_path)
    monkeypatch.setattr(provenance,'_weather_index',lambda:{'files':dict.fromkeys(names,'digest')})
    assert module.original_paths(tmp_path/prefix)==[tmp_path/names[0],tmp_path/names[1]]


@pytest.mark.parametrize('name',['prepare_from_source','assemble_from_source'])
def test_current_source_helpers_reuse_verified_inputs_without_old_weather_files(tmp_path,monkeypatch,name):
    from research.iowa_beta_qc import data as module
    inputs=tmp_path/'data';inputs.mkdir();(inputs/'manifest.json').write_text('{}')
    monkeypatch.setattr(module,'BASE',tmp_path)
    expected={'complete':True,'observations':220281}
    monkeypatch.setattr(module,'prepare',lambda base:expected)
    def no_csv(*args,**kwargs):raise AssertionError('Current prepared inputs must be reused')
    monkeypatch.setattr(module.pd,'read_csv',no_csv)
    assert getattr(module,name)(tmp_path)==expected
    assert not (tmp_path/'weather').exists()


@pytest.mark.parametrize('location',['legacy','canonical'])
def test_current_climate_fetch_uses_shared_store_without_creating_annual_files(tmp_path,monkeypatch,location):
    from research.iowa_beta_qc import ssp_climate as module
    import sys
    sites=pd.read_csv(module.OUT/'sites.csv').drop_duplicates('gddp_cell').sort_values('gddp_cell')
    old=tmp_path/'retired_annual_directory';current=tmp_path/'weather'
    monkeypatch.setattr(module,'RAW',old);monkeypatch.setattr(module,'WEATHER',current,raising=False)
    raw=old if location=='legacy' else current
    monkeypatch.setitem(sys.modules,'ee',None)
    receipt=module.fetch_year('ACCESS-CM2','ssp585',2041,sites,raw=raw)
    assert receipt['complete'] and receipt['query']['year']==2041
    assert not raw.exists()


@pytest.mark.parametrize('location',['legacy','canonical'])
def test_current_climate_download_uses_shared_store_without_importing_provider(tmp_path,monkeypatch,location):
    from research.iowa_beta_qc import ssp_climate as module
    import sys
    old=tmp_path/'retired_annual_directory';current=tmp_path/'weather'
    monkeypatch.setattr(module,'RAW',old);monkeypatch.setattr(module,'WEATHER',current,raising=False)
    monkeypatch.setitem(sys.modules,'ee',None)
    raw=old if location=='legacy' else current
    assert module.download(raw=raw)['complete']
    assert not raw.exists()


def test_current_weather_sharing_does_not_copy_or_recreate_annual_directory(tmp_path):
    from observations.weather_inputs import copy_weather_archive
    from simulation.common.data import BASE
    paths=copy_weather_archive(BASE,tmp_path/'new_working_release')
    assert {Path(p).name for p in paths}=={'historical.h5','baseline.h5','ssp.h5'}
    assert not (tmp_path/'new_working_release/weather').exists()


def test_external_missing_weather_does_not_silently_use_the_current_study(tmp_path,monkeypatch):
    from observations.weather_inputs import _native_windows
    from simulation.common import weather_store
    def no_global_read(*args,**kwargs):raise AssertionError('External weather must not fall back to the study')
    monkeypatch.setattr(weather_store,'read_year',no_global_read)
    units=pd.DataFrame(dict(sowing_date=['2020-04-01'],weather_cell=['c'],weather_latitude=[50.]))
    with pytest.raises(FileNotFoundError):_native_windows(tmp_path/'external',units)
