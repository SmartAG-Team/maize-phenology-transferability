"""One relational observation/weather source is consumed by all model families."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import pytest


@pytest.mark.parametrize('changed', ['manifest.json', 'native_inputs.npz'])
def test_shared_builder_rejects_cache_from_another_source(tmp_path, changed):
    from simulation.common.shared_data import build_shared_tables, table_paths
    from model.common.artifacts import sha
    folder=tmp_path/'release';inputs=folder/'data';inputs.mkdir(parents=True)
    for name in ['manifest.json','native_inputs.npz']:
        (inputs/name).write_bytes(b'original')
    paths=table_paths(tmp_path/'shared');paths['manifest'].parent.mkdir()
    for key in ['site','phen_ob','weather']:paths[key].write_bytes(key.encode())
    manifest=dict(schema='maize_shared_tables_v1',
        source_dataset_manifest_sha256=sha(inputs/'manifest.json'),
        native_input_cache_sha256=sha(inputs/'native_inputs.npz'),
        files={key:dict(sha256=sha(paths[key])) for key in ['site','phen_ob','weather']})
    paths['manifest'].write_text(json.dumps(manifest))
    assert build_shared_tables(folder,output=paths['manifest'].parent)==manifest
    (inputs/changed).write_bytes(b'another source')
    with pytest.raises(ValueError,match='Shared.*differ'):
        build_shared_tables(folder,output=paths['manifest'].parent)


def test_source_specific_coordinate_ids_are_stable():
    from simulation.common.shared_data import site_identifiers
    frame=pd.DataFrame(dict(source=['DWD','C2D2','DWD'],lat=[50.,50.,50.],lon=[8.,8.,8.]))
    ids=site_identifiers(frame)
    assert ids[0]==ids[2] and ids[0]!=ids[1]
    assert site_identifiers(frame.iloc[::-1])[0]==ids[2]


@pytest.mark.parametrize('weather_storage',['annual_npz','continuous_h5'])
def test_shared_tables_link_and_reconstruct_fitting_frames(tmp_path,weather_storage):
    from simulation.common.shared_data import build_shared_tables,attach_shared_tables
    from simulation.common.data import _load_frozen_dataset
    from model.common.schema import VERSION
    from model.common.artifacts import sha
    folder=tmp_path/'release';inputs=folder/'data';weather=folder/'weather/daily'
    inputs.mkdir(parents=True);weather.mkdir(parents=True)
    units=pd.DataFrame(dict(u=[0,1],unit=['u0','u1'],source=['DWD','C2D2'],latitude=[50.,50.],
        longitude=[8.,8.],sowing_date=['2020-04-01']*2,year=[2020]*2,weather_cell=['c','c'],
        site=['DWD:c','C2D2:c'],site_year=['DWD:c|2020','C2D2:c|2020']))
    labels=pd.DataFrame(dict(label_id=['a','b'],u=[0,1],unit=['u0','u1'],source=['DWD','C2D2'],
        lat=[50.,50.],lon=[8.,8.],year=[2020]*2,planting_date=['2020-04-01']*2,
        observation_date=['2020-04-02']*2,stage=['VE','VE'],stage_index=[0,0],elapsed_days=[1.,1.],
        observation_role=['stage_onset_date','stage_at_visit']))
    dates=labels.iloc[:1].assign(head=0,observed=1.)
    visits=labels.iloc[1:].assign(visit_das=1.,category_lower=1,category_upper=1)
    raw=np.full((2,5,3),12.,np.float32);raw[:,:,0]=10.;raw[:,:,1]=14.
    np.savez_compressed(inputs/'native_inputs.npz',raw=raw,lengths=[5,5],context=np.zeros((2,5),np.float32))
    for name,frame in dict(units=units,labels=labels,dates=dates,visits=visits).items():frame.to_csv(inputs/(name+'.csv.gz'),index=False)
    (inputs/'manifest.json').write_text(json.dumps(dict(version=VERSION,
        output_sha256={p.name:sha(p) for p in inputs.iterdir()})))
    for year in ([2020,2021] if weather_storage=='annual_npz' else []):
        days=pd.date_range(f'{year}-01-01',f'{year}-12-31').values.astype('datetime64[D]').astype('int64')
        temp=np.empty((1,len(days),2),np.float32);temp[:,:,0]=10.;temp[:,:,1]=14.
        path=weather/f'{year}.npz';np.savez_compressed(path,cells=['c'],dates=days,temperature=temp,valid=np.ones((1,len(days)),bool))
        path.with_suffix('.json').write_text(json.dumps(dict(npz_sha256=sha(path))))
    if weather_storage=='continuous_h5':
        from simulation.common.weather_store import create_store
        days=pd.date_range('2020-01-01','2021-12-31').values.astype('datetime64[D]')
        temperature=np.empty((1,len(days),2),np.float32);temperature[:,:,0]=10.;temperature[:,:,1]=14.
        create_store(folder/'weather/historical.h5',kind='historical',dates=days,cells=['c'],
            temperature=temperature,receipts={str(y):{'npz_sha256':str(y)} for y in [2020,2021]})
    target=tmp_path/'shared'
    result=build_shared_tables(folder,output=target)
    assert result['site_rows']==2 and result['phenology_rows']==2
    site=pd.read_csv(target/'site.csv');phen=pd.read_csv(target/'phen_ob.csv.gz');daily=pd.read_csv(target/'weather.csv.gz')
    assert list(site)==['site_id','source','lat','lon']
    assert list(daily)==['site_id','date','meanT']
    assert phen.site_id.isin(site.site_id).all() and daily.site_id.isin(site.site_id).all()
    assert not daily.duplicated(['site_id','date']).any() and (daily.meanT==12).all()
    loaded=attach_shared_tables(_load_frozen_dataset(folder),output=target)
    pd.testing.assert_series_equal(loaded.labels.label_id,labels.label_id)
    np.testing.assert_array_equal(loaded.raw,raw)
    assert loaded.units.site_id.nunique()==2
    assert loaded.dates['head'].tolist()==[0] and loaded.visits.category_lower.tolist()==[1]
    # A changed common input cannot silently reuse the existing weather cache.
    with (target/'weather.csv.gz').open('ab') as stream:stream.write(b'changed')
    with pytest.raises(ValueError,match='shared.*checksum|Shared.*checksum'):
        attach_shared_tables(_load_frozen_dataset(folder),output=target)


def test_published_models_use_one_shared_site_observation_weather_source():
    from simulation.common.data import load_dataset
    from simulation.common.shared_data import table_paths
    data=load_dataset()
    assert len(data.site_table)==4530 and len(data.phen_ob_table)==220281
    assert data.weather_table==table_paths()['weather']
    assert data.shared_manifest['inputs_shared_across_models'] is True
    assert data.units.site_id.isin(data.site_table.site_id).all()
    assert data.labels.site_id.isin(data.site_table.site_id).all()
