"""Daily SSP weather windows and equal-year period comparisons."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from observations.daylength import daylength
from simulation.provenance import verify_recorded_hash
from .data import CLIMATE_RAW as RAW
from .weather_store import store_path,read_year

def build_inputs(sites,dates,temperature,cells,year):
    dates=np.asarray(dates,dtype='datetime64[D]')
    if len(dates)!=temperature.shape[1] or not np.all(np.diff(dates)==np.timedelta64(1,'D')):
        raise ValueError('Continuous daily climate calendar required')
    sowing=np.datetime64(f'{year}-01-01')+(sites.sowing_doy.to_numpy(int)-1).astype('timedelta64[D]')
    windows=sowing[:,None]+np.arange(367).astype('timedelta64[D]')[None,:]
    at=np.searchsorted(dates,windows)
    if at.max()>=len(dates) or not np.array_equal(dates[at],windows):
        raise ValueError('Climate calendar does not cover planting windows')
    index=pd.Index(cells).get_indexer(sites.gddp_cell)
    if (index<0).any():raise ValueError('Unknown climate cell')
    # Preserve raw provider values in the archive; rectify reversed extremes only
    # at the prediction boundary, retaining their mean and absolute daily range.
    thermal=np.sort(temperature[index[:,None],at,:],axis=2)
    doy=pd.DatetimeIndex(windows.ravel()).dayofyear.to_numpy().reshape(windows.shape)
    light=daylength(doy,sites.latitude.to_numpy()[:,None])
    raw=np.concatenate([thermal,light[:,:,None]],axis=2).astype(np.float32)
    sow_doy=sites.sowing_doy.to_numpy()
    context=np.column_stack([sites.mat_c,sites.dtr_c,np.sin(2*np.pi*sow_doy/365.25),
                            np.cos(2*np.pi*sow_doy/365.25),light[:,0]]).astype(np.float32)
    valid=np.isfinite(raw).all(axis=(1,2)) & np.isfinite(context).all(axis=1)
    return raw,context,valid

def period_responses(schedules):
    """Equal-year period means; one complete site cohort for every comparison.

    Input: GCM × period (historical, SSP245, SSP585) × year × site ×
    phenology model × endpoint (VT, R6). Output retains GCM, SSP, site,
    model and endpoint estimands (R6-date change, VT–R6-duration change).
    Climate years are averaged within period, never treated as paired years.
    """
    x=np.asarray(schedules,float)
    if x.ndim!=6 or x.shape[1]!=3 or x.shape[-1]!=2:raise ValueError('Aligned period schedules required')
    eligible=np.isfinite(x).all(axis=(0,1,2,4,5))
    if not eligible.any():raise ValueError('No complete sites across climate and phenology models')
    means=x[:,:,:,eligible,:,:].mean(axis=2)
    change=means[:,1:]-means[:,0:1]
    result=np.stack([change[...,1],change[...,1]-change[...,0]],axis=-1)
    return result,eligible

def climate_year(model,scenario,year,raw=RAW):
    kind='baseline' if scenario=='historical' or (scenario=='ssp245' and int(year)==2015) else 'ssp'
    raw=Path(raw)
    legacy=Path(__file__).resolve().parents[2]/'data/raw/nex_gddp_cmip6_20261030'
    path=store_path(kind,raw)
    if raw.resolve()==legacy.resolve():path=store_path(kind)
    if path.is_file():
        return read_year(path,year,gcm=model,scenario=scenario)
    path=Path(raw)/f'{model}_{scenario}_{year}.npz'
    receipt=json.loads(path.with_suffix('.json').read_text())
    if not verify_recorded_hash(path, receipt['sha256']):raise ValueError('Changed climate input: '+str(path))
    with np.load(path) as z:return z['dates'],z['temperature_C'],z['cells'],receipt['sha256']

