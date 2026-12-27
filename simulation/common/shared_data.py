"""Shared site, phenology and daily-mean weather tables for every model family."""
from pathlib import Path
import argparse
import gzip
import hashlib
import io
import json

import numpy as np
import pandas as pd

from data_paths import ROOT, PHEN_OB, WEATHER, OTHER, dataset_file, weather_directory, release_directory
from simulation.provenance import sha
from model.common.schema import STAGES, VERSION
from .weather_store import store_path,historical_year

ROLES={'stage_onset_date':'stage_arrival_date','stage_at_visit':'growth_stage_assessment'}


def table_paths(output=None):
    if output is not None:
        folder=Path(output)
        return {key:folder/name for key,name in [('site','site.csv'),('phen_ob','phen_ob.csv.gz'),
            ('weather','weather.csv.gz'),('manifest','shared_data_manifest.json')]}
    manifest=OTHER/'shared_data_manifest.json'
    modern=manifest.exists() and json.loads(manifest.read_text()).get('schema')=='maize_shared_tables_v2'
    return dict(site=PHEN_OB/'site.csv',phen_ob=PHEN_OB/'phen_ob.csv.gz',
        weather=store_path('historical') if modern else WEATHER/'weather.csv.gz',manifest=manifest)


def site_identifiers(frame):
    source=frame.source.astype(str)
    lat=pd.to_numeric(frame['lat']);lon=pd.to_numeric(frame['lon'])
    if not np.isfinite(lat).all() or not np.isfinite(lon).all() or (lat.abs()>90).any() or (lon.abs()>180).any():
        raise ValueError('Finite WGS84 site coordinates required')
    return np.array(['S_'+hashlib.sha256(f'{s}|{a:.9f}|{b:.9f}'.encode()).hexdigest()[:16]
        for s,a,b in zip(source,lat,lon)],dtype=str)


def _verify_files(paths):
    manifest=json.loads(paths['manifest'].read_text())
    if manifest.get('schema') not in ['maize_shared_tables_v1','maize_shared_tables_v2']:raise ValueError('Unsupported shared data schema')
    for key in ['site','phen_ob','weather']:
        if sha(paths[key])!=manifest['files'][key]['sha256']:
            raise ValueError('Shared '+key+' checksum differs; rebuild the shared tables')
    return manifest


def _verify_source(manifest, base):
    if manifest['source_dataset_manifest_sha256']!=sha(dataset_file(base,'manifest.json')):
        raise ValueError('Shared observations and selected prepared release differ')
    if manifest['native_input_cache_sha256']!=sha(dataset_file(base,'native_inputs.npz')):
        raise ValueError('Shared weather cache differs from its verified daily source')


def build_shared_tables(base=None, *, output=None, force=False):
    from .data import BASE,_load_frozen_dataset
    base=release_directory(BASE if base is None else base);paths=table_paths(output)
    if output is None and paths['weather'].suffix=='.h5' and force:
        raise ValueError('Continuous weather is rebuilt with observations.consolidate_weather; shared table checks require no --force')
    if paths['manifest'].exists() and not force:
        manifest=_verify_files(paths)
        _verify_source(manifest,base)
        return manifest
    data=_load_frozen_dataset(base)
    units=data.units.copy();units['site_id']=site_identifiers(units.rename(columns={'latitude':'lat','longitude':'lon'}))
    sites=units[['site_id','source','latitude','longitude']].rename(columns={'latitude':'lat','longitude':'lon'}).drop_duplicates()
    if sites.site_id.duplicated().any():raise ValueError('Site identifier collision or inconsistent coordinates')
    sites=sites.sort_values('site_id').reset_index(drop=True)
    labels=data.labels
    if labels.label_id.duplicated().any():raise ValueError('One stable identifier per phenology observation required')
    observations=pd.DataFrame(dict(observation_id=labels.label_id,
        site_id=labels.u.map(units.set_index('u').site_id),sequence_id=labels.unit,year=labels.year,
        planting_date=labels.planting_date,date=labels.observation_date,stage=labels.stage,
        observation_type=labels.observation_role.map(ROLES)))
    if observations.isna().any().any() or not observations.site_id.isin(sites.site_id).all():
        raise ValueError('Broken phenology-to-site relationship')
    if not observations.stage.isin(STAGES).all():raise ValueError('Unknown retained maize stage')
    mapping=units[['site_id','weather_cell']].drop_duplicates()
    if mapping.site_id.duplicated().any():raise ValueError('One source weather cell per observation site required')
    mapping=mapping.set_index('site_id').weather_cell
    years=pd.to_datetime(units.sowing_date).dt.year.to_numpy()
    requested=pd.concat([pd.DataFrame(dict(site_id=units.site_id,year=years)),
        pd.DataFrame(dict(site_id=units.site_id,year=years+1))]).drop_duplicates()
    sowing=pd.to_datetime(units.sowing_date).to_numpy(dtype='datetime64[D]').astype('int64')
    calendar=sowing[:,None]+np.arange(data.raw.shape[1])[None,:]
    for path in paths.values():path.parent.mkdir(parents=True,exist_ok=True)
    temporary={key:path.with_name(path.name+'.tmp') for key,path in paths.items() if key!='manifest'}
    sites.to_csv(temporary['site'],index=False,float_format='%.17g')
    observations.to_csv(temporary['phen_ob'],index=False,compression={'method':'gzip','mtime':0})
    weather_rows=0;first_date=None;last_date=None;sources={};validated=0
    with temporary['weather'].open('wb') as binary:
        with gzip.GzipFile(filename='',mode='wb',fileobj=binary,mtime=0,compresslevel=1) as zipped:
            with io.TextIOWrapper(zipped,encoding='utf-8',newline='') as stream:
                for year,group in requested.groupby('year',sort=True):
                    source=historical_year(base,int(year));sources[str(year)]=source['digest']
                    dates,temperature,valid,cells=(source[name] for name in ['dates','temperature','valid','cells'])
                    if not np.all(np.diff(dates)==1):raise ValueError('Nonconsecutive source weather calendar')
                    index=pd.Index(cells)
                    site_ids=np.array(sorted(group.site_id.unique()),dtype=str)
                    at=index.get_indexer(mapping.loc[site_ids])
                    if (at<0).any():raise ValueError('Site absent from source weather cells')
                    # Check every original model day, rather than merely a sample.
                    row,col=np.where((calendar>=dates[0])&(calendar<=dates[-1])&
                        (np.arange(data.raw.shape[1])[None,:]<data.lengths[:,None]))
                    if len(row):
                        ci=index.get_indexer(units.weather_cell.iloc[row]);di=calendar[row,col]-dates[0]
                        if (ci<0).any() or not valid[ci,di].all():raise ValueError('Model day absent from valid source forcing')
                        np.testing.assert_array_equal(temperature[ci,di],data.raw[row,col,:2])
                        validated+=len(row)
                    means=temperature[at].mean(axis=2,dtype=np.float32)
                    good=valid[at]&np.isfinite(temperature[at]).all(axis=2)
                    r,c=np.where(good)
                    values=pd.DataFrame(dict(site_id=site_ids[r],date=dates[c].astype('datetime64[D]').astype(str),meanT=means[r,c]))
                    if values.duplicated(['site_id','date']).any():raise ValueError('Repeated site-date weather key')
                    values.to_csv(stream,index=False,header=weather_rows==0,float_format='%.9g')
                    weather_rows+=len(values)
                    if len(c):
                        a=str(dates[c].min().astype('datetime64[D]'));b=str(dates[c].max().astype('datetime64[D]'))
                        first_date=a if first_date is None else min(first_date,a)
                        last_date=b if last_date is None else max(last_date,b)
    if validated!=int(data.lengths.sum()):raise ValueError('Incomplete shared-weather reconstruction of model inputs')
    for key,path in temporary.items():path.replace(paths[key])
    manifest=dict(schema='maize_shared_tables_v1',source_version=VERSION,
        source_dataset_manifest_sha256=sha(dataset_file(base,'manifest.json')),
        native_input_cache_sha256=sha(dataset_file(base,'native_inputs.npz')),
        site_rows=len(sites),phenology_rows=len(observations),weather_rows=weather_rows,
        site_key='site_id',weather_key=['site_id','date'],observation_key='observation_id',
        site_definition='Source-specific observation coordinates; distinct from the source weather grid cell',
        weather_units=dict(meanT='degree_Celsius',date='UTC calendar date'),
        site_coordinate_reference='WGS84 longitude and latitude in degrees',
        first_weather_date=first_date,last_weather_date=last_date,
        model_weather_days_verified=validated,provider_year_sha256=sources,
        inputs_shared_across_models=True,model_specific_weather_files=False,
        temperature_range='Original shared minimum/maximum temperatures remain in the frozen forcing cache; every model day is checked against the daily source during table construction',
        files={key:dict(path=str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
            bytes=path.stat().st_size,sha256=sha(path)) for key,path in paths.items() if key!='manifest'})
    target=paths['manifest'].with_name(paths['manifest'].name+'.tmp')
    target.write_text(json.dumps(manifest,indent=2)+'\n');target.replace(paths['manifest'])
    return manifest


def attach_shared_tables(data, *, output=None, verify=True):
    paths=table_paths(output)
    manifest=_verify_files(paths) if verify else json.loads(paths['manifest'].read_text())
    _verify_source(manifest,data.base)
    sites=pd.read_csv(paths['site'],float_precision='round_trip')
    observations=pd.read_csv(paths['phen_ob'],keep_default_na=False)
    if list(sites)!=['site_id','source','lat','lon'] or sites.site_id.duplicated().any():raise ValueError('Unique site table required')
    if observations.observation_id.duplicated().any() or not observations.site_id.isin(sites.site_id).all():
        raise ValueError('Broken phenology observation or site foreign key')
    if set(observations.observation_id)!=set(data.labels.label_id):raise ValueError('Shared observations differ from frozen observation identities')
    ordered=observations.set_index('observation_id').loc[data.labels.label_id].reset_index()
    joined=ordered.merge(sites,on='site_id',how='left',validate='many_to_one',sort=False)
    expected=data.labels.reset_index(drop=True)
    checks={'year':'year','planting_date':'planting_date','date':'observation_date','stage':'stage','source':'source'}
    for new,old in checks.items():
        if not np.array_equal(joined[new].astype(str),expected[old].astype(str)):
            raise ValueError('Shared '+new+' differs from the fitted observation release')
    if not np.array_equal(joined.observation_type,expected.observation_role.map(ROLES)):
        raise ValueError('Shared observation types differ')
    np.testing.assert_allclose(joined[['lat','lon']],expected[['lat','lon']],rtol=0,atol=1e-12)
    labels=data.labels.copy();labels['site_id']=joined.site_id.to_numpy()
    # The normalized table supplies all observation targets; frozen columns retain
    # conversion/group provenance required to reproduce the published calibration.
    for new,old in checks.items():labels[old]=joined[new].to_numpy()
    labels['lat']=joined.lat.to_numpy();labels['lon']=joined.lon.to_numpy()
    labels['elapsed_days']=(pd.to_datetime(labels.observation_date)-pd.to_datetime(labels.planting_date)).dt.days.to_numpy(float)
    labels['stage_index']=pd.Categorical(labels.stage,categories=list(STAGES),ordered=True).codes.astype(int)
    data.labels=labels
    data.units=data.units.copy()
    data.units['site_id']=site_identifiers(data.units.rename(columns={'latitude':'lat','longitude':'lon'}))
    if not data.units.site_id.isin(sites.site_id).all():raise ValueError('Model unit lacks a shared site')
    data.dates=labels[labels.observation_role.eq('stage_onset_date')].copy()
    data.dates['head']=data.dates.stage_index.astype(int);data.dates['observed']=data.dates.elapsed_days
    data.visits=labels[labels.observation_role.eq('stage_at_visit')].copy()
    data.visits['visit_das']=data.visits.elapsed_days
    data.visits['category_lower']=data.visits.stage_index.astype(int)+1;data.visits['category_upper']=data.visits.category_lower
    data.site_table=sites;data.phen_ob_table=observations;data.weather_table=paths['weather'];data.shared_manifest=manifest
    return data


if __name__=='__main__':
    from .data import BASE
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=BASE);parser.add_argument('--output',type=Path)
    parser.add_argument('--force',action='store_true')
    args=parser.parse_args()
    result=build_shared_tables(args.data,output=args.output,force=args.force)
    print(json.dumps({key:result[key] for key in ['site_rows','phenology_rows','weather_rows','model_weather_days_verified']}))
