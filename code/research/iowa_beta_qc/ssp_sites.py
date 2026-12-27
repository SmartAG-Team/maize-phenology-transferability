"""Reconstruct SSP locations and fixed management from the qualified cohort."""

from data_paths import release_directory, resolve_legacy_path

from data_paths import dataset_file

from pathlib import Path

import numpy as np

import pandas as pd

from .data import BASE

from .ssp_climate import OUT

def build(base=BASE,out=OUT):
    base,out=release_directory(base),resolve_legacy_path(out);out.mkdir(parents=True,exist_ok=True)
    units=pd.read_csv((dataset_file(base, 'units.csv.gz')))
    units['sowing_doy']=pd.to_datetime(units.sowing_date).dt.dayofyear
    memberships=[]
    for folder in sorted((base/'fits').glob('spatial_*')):
        m=pd.read_csv(folder/'memberships.csv.gz');m=m[m.role.eq('test')]
        memberships.append(pd.DataFrame({'u':m.u,'case':folder.name}))
    units=units.merge(pd.concat(memberships),on='u',validate='one_to_one')
    assert units.groupby('weather_cell').case.nunique().eq(1).all()
    sites=units.groupby('weather_cell',sort=True).agg(latitude=('weather_latitude','first'),
        longitude=('weather_longitude','first'),sowing_doy=('sowing_doy','median'),mat_c=('mat_c','first'),
        dtr_c=('dtr_c','first'),en_zone=('en_zone','first'),case=('case','first'),sequences=('u','size')).reset_index()
    sites.sowing_doy=np.rint(sites.sowing_doy).astype(int)
    sites['gddp_lat']=np.floor(sites.latitude*4)/4+.125
    sites['gddp_lon']=np.floor(sites.longitude*4)/4+.125
    sites['gddp_cell']=[f'{a:.3f}_{o:.3f}' for a,o in zip(sites.gddp_lat,sites.gddp_lon)]
    sites.to_csv(out/'sites.csv',index=False)
    return sites

if __name__=='__main__':build()
