"""Reuse verified daily climate stores; acquire provider data only in explicit staging directories.

Current and legacy study paths both resolve to the shared HDF5 files. Optional
provider acquisition uses existing Earth Engine credentials without copying them.
"""

from simulation.provenance import verify_recorded_hash
from data_paths import WEATHER

from pathlib import Path

from concurrent.futures import ThreadPoolExecutor, as_completed

import argparse, calendar, hashlib, json, time

import numpy as np

import pandas as pd

ROOT=Path(__file__).resolve().parents[3]

OUT=ROOT/'data/simulation_results/iowa_ssp_20261030'

RAW=ROOT/'data/raw/nex_gddp_cmip6_20261030'

MODELS=('ACCESS-CM2','CNRM-CM6-1','IPSL-CM6A-LR','MIROC6','MPI-ESM1-2-HR')

SCENARIOS=('ssp245','ssp585')

HISTORICAL=tuple(range(1995,2015))

FUTURE=tuple(range(2041,2061))

COLLECTION='NASA/GDDP-CMIP6'

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def decode_features(features,cells,days):
    result=np.full((len(cells),days,2),np.nan,np.float32)
    index={cell:i for i,cell in enumerate(cells)};seen=set()
    for feature in features:
        properties=feature['properties'];cell=properties['cell']
        if cell in seen:raise ValueError('Duplicate climate cell')
        seen.add(cell)
        values=np.asarray(properties['array'],np.float64)
        if values.shape!=(days,2):raise ValueError('Incomplete daily calendar')
        values-=273.15
        if not np.isfinite(values).all():raise ValueError('Nonfinite climate temperatures')
        if values.min() < -100 or values.max() > 65:raise ValueError('Temperature unit or range error')
        result[index[cell]]=values
    return result

def jobs():
    for model in MODELS:
        for year in HISTORICAL:yield model,'historical',year
        # 2015 supplies the continuation of late 2014 sowing windows only.
        yield model,'ssp245',2015
        for scenario in SCENARIOS:
            for year in (*FUTURE,2061):yield model,scenario,year

def fetch_year(model,scenario,year,sites,raw=RAW):
    from simulation.common.weather_store import climate_receipt
    if Path(raw).resolve() in [RAW.resolve(),WEATHER.resolve()]:
        receipt=climate_receipt(model,scenario,int(year))
        if receipt['query']['cells']!=sites.gddp_cell.to_list():
            raise ValueError('Requested climate cells differ from the shared study store')
        return receipt
    import ee
    raw=Path(raw);raw.mkdir(parents=True,exist_ok=True)
    stem=f'{model}_{scenario}_{year}'
    target=raw/(stem+'.npz');receipt=raw/(stem+'.json')
    cells=sites.gddp_cell.to_list()
    query=dict(collection=COLLECTION,model=model,scenario=scenario,year=year,
               variables=['tasmin','tasmax'],sampling='native-containing-cell',cells=cells)
    if target.exists() and receipt.exists():
        r=json.loads(receipt.read_text())
        if r['query']==query and verify_recorded_hash(target, r['sha256']):return r
    points=ee.FeatureCollection([ee.Feature(ee.Geometry.Point([r.gddp_lon,r.gddp_lat]),
                                           {'cell':r.gddp_cell}) for r in sites.itertuples()])
    c=ee.ImageCollection(COLLECTION).filter(ee.Filter.eq('model',model)).filter(
        ee.Filter.eq('scenario',scenario)).filterDate(f'{year}-01-01',f'{year+1}-01-01').sort('system:time_start')
    metadata=ee.Dictionary({'ids':c.aggregate_array('system:index'),'dates':c.aggregate_array('system:time_start'),
        'versions':c.aggregate_array('version'),
        'interpolated_ids':c.filter(ee.Filter.eq('interpolated','true')).aggregate_array('system:index')}).getInfo()
    days=366 if calendar.isleap(year) else 365
    dates=pd.to_datetime(metadata['dates'],unit='ms').values.astype('datetime64[D]')
    expected=pd.date_range(f'{year}-01-01',f'{year}-12-31').values.astype('datetime64[D]')
    if not np.array_equal(dates,expected):raise ValueError('Incomplete or duplicate climate source dates: '+stem)
    sampled=c.select(['tasmin','tasmax']).toArray().sampleRegions(collection=points,properties=['cell'],
        projection=c.first().select('tasmin').projection(),geometries=False,tileScale=4).getInfo()
    temperature=decode_features(sampled['features'],cells,days)
    temporary=raw/(stem+'.part.npz')
    np.savez_compressed(temporary,cells=np.asarray(cells),dates=dates,temperature_C=temperature)
    temporary.replace(target)
    r=dict(complete=True,query=query,source=metadata,sha256=sha(target),
           complete_cells=int(np.isfinite(temperature).all(axis=(1,2)).sum()),
           requested_cells=len(cells),days=days,unit='°C',
           reversed_extrema_count=int((temperature[:,:,0]>temperature[:,:,1]).sum()),
           maximum_reversal_C=float(max(0,np.nanmax(temperature[:,:,0]-temperature[:,:,1]))),
           archived_values='Original extrema; model preprocessing orders reversed pairs and preserves their mean')
    receipt.write_text(json.dumps(r,indent=2)+'\n')
    return r

def download(workers=3,raw=RAW):
    from simulation.common.weather_store import store_path,verify_store
    if Path(raw).resolve() in [RAW.resolve(),WEATHER.resolve()]:
        for kind in ['baseline','ssp']:verify_store(store_path(kind))
        return json.loads((OUT/'climate_download_verification.json').read_text())
    import ee
    ee.Initialize(project='ee-gangzhaomodel')
    sites=pd.read_csv(OUT/'sites.csv').drop_duplicates('gddp_cell').sort_values('gddp_cell')
    receipts=[]
    def retry(job):
        for attempt in range(3):
            try:return fetch_year(*job,sites,raw)
            except Exception:
                if attempt==2:raise
                time.sleep(2*(attempt+1))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        work={executor.submit(retry,job):job for job in jobs()}
        failures=[]
        for future in as_completed(work):
            try:result=future.result()
            except Exception as error:
                failures.append((work[future],str(error)))
                print('FAILED',*work[future],str(error),flush=True)
                continue
            receipts.append(result)
            print(len(receipts),len(work),*work[future],result['complete_cells'],flush=True)
    if failures:raise RuntimeError('Climate retrieval failures: '+str(failures))
    summary=dict(complete=True,models=list(MODELS),periods={'historical':[1995,2014],'future':[2041,2060]},
                 scenarios=list(SCENARIOS),annual_files=len(receipts),
                 historical_continuation='2015 SSP2-4.5 only for continuation of 2014 planting windows',
                 raw_directory=str(raw),sites_sha256=sha(OUT/'sites.csv'),files={
                     f'{r["query"]["model"]}_{r["query"]["scenario"]}_{r["query"]["year"]}.npz':r['sha256'] for r in receipts})
    (OUT/'climate_download_verification.json').write_text(json.dumps(summary,indent=2)+'\n')
    return summary

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=3)
    args=parser.parse_args();download(args.workers)
