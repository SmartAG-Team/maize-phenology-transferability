"""Source-preserving joint data assembly and frozen geographic holdouts."""

from __future__ import annotations

from data_paths import resolve_legacy_path

from data_paths import weather_directory

import hashlib

import json

from pathlib import Path

import numpy as np

import pandas as pd

from observations.daylength import daylength

from observations.weather import assemble_das0

ROOT = Path(__file__).resolve().parents[2]

def sha(path):
    digest = hashlib.sha256()
    path=resolve_legacy_path(path)
    if not path.is_file():
        from simulation.provenance import archived_digest
        return archived_digest(path)
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def copy_weather_archive(source_base, destination_base):
    """Reuse consolidated weather; preserve copy compatibility for explicit annual archives."""
    from simulation.common.weather_store import historical_path,verify_store
    path=historical_path(source_base)
    if path is not None:
        paths=[path]+[path.with_name(kind+'.h5') for kind in ['baseline','ssp'] if path.with_name(kind+'.h5').is_file()]
        for shared in paths:verify_store(shared)
        return paths
    import shutil
    shutil.copytree(weather_directory(source_base), weather_directory(destination_base),
        dirs_exist_ok=True, ignore=shutil.ignore_patterns('native_inputs.npz'))

def _native_windows(base, units):
    weather = (weather_directory(base))
    from simulation.common.weather_store import historical_path,read_year
    path=historical_path(base)
    if path is not None:
        years={}
        first=pd.to_datetime(units.sowing_date).min().year
        last=(pd.to_datetime(units.sowing_date).max()+pd.Timedelta(days=366)).year
        for year in range(first,last+1):
            days,temperature,cells,digest=read_year(path,year)
            years[year]=(days.astype('int64'),temperature,{str(cell):i for i,cell in enumerate(cells)})
        result=[];lengths=[]
        for row in units.itertuples():
            start=pd.Timestamp(row.sowing_date);end=start+pd.Timedelta(days=366)
            selected=[years[y] for y in range(start.year,end.year+1) if row.weather_cell in years[y][2]]
            days=np.concatenate([a[0] for a in selected]) if selected else np.empty(0,np.int64)
            temperature=np.concatenate([a[1][a[2][row.weather_cell]] for a in selected]) if selected else np.empty((0,2),np.float32)
            values,length=assemble_das0(row.sowing_date,days,temperature)
            light=daylength(pd.date_range(start,periods=367).dayofyear.to_numpy(),row.weather_latitude).astype(np.float32)
            result.append(np.column_stack([values,light]).astype(np.float32));lengths.append(length)
        return np.stack(result),np.asarray(lengths,np.int64),[path]
    requests = json.loads((weather / 'requested_year_cells.json').read_text())
    years = {}
    paths = []
    for year, expected_cells in sorted(requests.items()):
        path, receipt_path = weather / 'daily' / f'{year}.npz', weather / 'daily' / f'{year}.json'
        if not path.exists() or not receipt_path.exists():
            raise FileNotFoundError(f'Common daily weather year {year} is not yet complete')
        receipt = json.loads(receipt_path.read_text())
        if receipt.get('npz_sha256') != sha(path):
            raise ValueError(f'Common daily weather checksum differs: {path}')
        with np.load(path, allow_pickle=False) as z:
            cells, dates, temperature, valid = z['cells'], z['dates'], z['temperature'], z['valid']
        if set(cells) != set(expected_cells) or temperature.shape != (len(cells), len(dates), 2):
            raise ValueError(f'Common daily weather axis mismatch: {path}')
        if len(np.unique(dates)) != len(dates) or not np.all(np.diff(dates) == 1):
            raise ValueError(f'Duplicated or nonconsecutive native calendar: {path}')
        temperature[~valid] = np.nan
        years[int(year)] = (dates, temperature, {str(cell): i for i, cell in enumerate(cells)})
        paths.extend([path, receipt_path])
    windows, lengths = [], []
    cache = {}
    for row in units.itertuples():
        key = row.weather_cell, row.sowing_date
        if key not in cache:
            sow = pd.Timestamp(row.sowing_date)
            end = sow + pd.Timedelta(days=366)
            day_arrays, value_arrays = [], []
            for year in range(sow.year, end.year + 1):
                if year not in years:
                    continue
                days, values, index = years[year]
                if row.weather_cell in index:
                    day_arrays.append(days)
                    value_arrays.append(values[index[row.weather_cell]])
            native_days = np.concatenate(day_arrays) if day_arrays else np.array([], np.int64)
            native_temperature = np.concatenate(value_arrays) if value_arrays else np.empty((0, 2), np.float32)
            temperature, length = assemble_das0(row.sowing_date, native_days, native_temperature)
            calendar = pd.date_range(row.sowing_date, periods=367).dayofyear.to_numpy()
            light = daylength(calendar, row.weather_latitude).astype(np.float32)
            cache[key] = np.column_stack([temperature, light]).astype(np.float32), length
        values, length = cache[key]
        windows.append(values)
        lengths.append(length)
    return np.stack(windows), np.asarray(lengths, np.int64), paths
