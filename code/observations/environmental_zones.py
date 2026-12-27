"""Reproducible post-hoc assignment to the published European EnS/EnZ v8.

Run with ``PYTHONPATH=code .venv/bin/python -m observations.environmental_zones``.
The original MAT ``zone`` column is retained. No model is fitted here.
"""
from data_paths import resolve_legacy_path


from pathlib import Path

from urllib.request import urlopen

import hashlib

import zipfile

import numpy as np

import pandas as pd

import pyproj

import shapefile

import shapely

from shapely.geometry import shape

ROOT = Path(__file__).resolve().parents[2]

RAW = ROOT / 'data/raw/europe_en_zones'

DOWNLOAD = 'https://datashare.ed.ac.uk/bitstreams/f77b7b56-58a3-4d77-aa72-b8cf4b648a4f/download'

ZIP_SHA256 = '40864992e6815cbcb616e93ffe394ac338634614a41ea5856473ce7e4c5cbf96'

ZONE_NAMES = {
    'ALN': 'Alpine North', 'BOR': 'Boreal', 'NEM': 'Nemoral',
    'ATN': 'Atlantic North', 'ALS': 'Alpine South', 'CON': 'Continental',
    'ATC': 'Atlantic Central', 'PAN': 'Pannonian', 'LUS': 'Lusitanian',
    'ANA': 'Anatolian', 'MDM': 'Mediterranean Mountains',
    'MDN': 'Mediterranean North', 'MDS': 'Mediterranean South',
}

def sha(path):
    return hashlib.sha256(resolve_legacy_path(path).read_bytes()).hexdigest()

def acquire(raw=RAW):
    """Fetch the original repository ZIP if absent; verify its fixed checksum."""
    raw = Path(raw)
    raw.mkdir(parents=True, exist_ok=True)
    archive = raw / 'EnSv8.zip'
    if not archive.exists():
        archive.write_bytes(urlopen(DOWNLOAD, timeout=60).read())
    if sha(archive) != ZIP_SHA256:
        raise ValueError('EnSv8.zip differs from the verified repository original')
    # Extraction from the verified archive prevents stale/edited shape components.
    with zipfile.ZipFile(archive) as zipped:
        zipped.extractall(raw / 'EnSv8')
    return raw / 'EnSv8/EnSv8'

def _polygons(directory, stem):
    reader = shapefile.Reader(str(Path(directory) / stem))
    records = [record.as_dict() for record in reader.records()]
    polygons = []
    audit = []
    for rec, shp in zip(records, reader.shapes()):
        original = shape(shp.__geo_interface__)
        geometry = original if original.is_valid else shapely.make_valid(original)
        audit.append({
            'record': rec, 'original_valid': bool(original.is_valid),
            'original_validity_reason': shapely.is_valid_reason(original),
            'operation': 'none' if original.is_valid else 'shapely.make_valid',
            'original_area_m2': original.area, 'processed_area_m2': geometry.area,
            'area_difference_m2': geometry.area - original.area,
        })
        polygons.append(geometry)
    return records, polygons, audit

def _membership(points, polygons):
    """Exact polygon covers, including boundaries; no spatial extrapolation."""
    return np.stack([shapely.covers(polygon, points) for polygon in polygons], axis=1)

def assign_en_zones(cells, raw=RAW):
    """Return (mapping, geometry_audit), preserving one row per weather cell.

    Required fields: weather_cell, weather_latitude, weather_longitude.
    en_zone_status is assigned, no_coverage, ambiguous_boundary, or
    invalid_coordinates. Uncovered valid points use the nearest zone polygon
    in EPSG:3035, retaining original coverage status, method and distance.
    """
    directory = acquire(raw)
    frame = cells.copy()
    if frame.weather_cell.duplicated().any():
        raise ValueError('weather_cell must be unique')
    lat = pd.to_numeric(frame.weather_latitude, errors='coerce').to_numpy(float)
    lon = pd.to_numeric(frame.weather_longitude, errors='coerce').to_numpy(float)
    valid = np.isfinite(lat) & np.isfinite(lon) & (abs(lat) <= 90) & (abs(lon) <= 180)
    crs = pyproj.CRS.from_wkt((directory / 'enz_v8.prj').read_text())
    transform = pyproj.Transformer.from_crs(4326, crs, always_xy=True)
    x = np.full(len(frame), np.nan)
    y = np.full(len(frame), np.nan)
    x[valid], y[valid] = transform.transform(lon[valid], lat[valid])
    points = shapely.points(x, y)
    z_records, z_polygons, z_audit = _polygons(directory, 'enz_v8')
    s_records, s_polygons, s_audit = _polygons(directory, 'ens_v8')
    zm = _membership(points, z_polygons)
    sm = _membership(points, s_polygons)
    frame['en_x_m'] = x
    frame['en_y_m'] = y
    frame['en_zone'] = ''
    frame['en_zone_id'] = pd.array([pd.NA] * len(frame), dtype='Int64')
    frame['en_zone_name'] = ''
    frame['en_zone_match_count'] = zm.sum(axis=1)
    frame['en_zone_status'] = np.where(~valid, 'invalid_coordinates',
        np.where(zm.sum(axis=1) == 0, 'no_coverage',
        np.where(zm.sum(axis=1) == 1, 'assigned', 'ambiguous_boundary')))
    frame['en_zone_original_status'] = frame.en_zone_status
    frame['en_zone_assignment'] = np.where(frame.en_zone_status.eq('assigned'), 'polygon', '')
    frame['en_zone_distance_m'] = np.where(frame.en_zone_status.eq('assigned'), 0., np.nan)
    frame['en_zone_candidates'] = [
        '|'.join(z_records[j]['EnZ_name'] for j in np.flatnonzero(row)) for row in zm]
    frame['en_stratum'] = ''
    frame['en_stratum_match_count'] = sm.sum(axis=1)
    frame['en_stratum_candidates'] = [
        '|'.join(s_records[j]['EnS_name'] for j in np.flatnonzero(row)) for row in sm]
    for j, rec in enumerate(z_records):
        keep = zm[:, j] & (zm.sum(axis=1) == 1) & valid
        frame.loc[keep, 'en_zone'] = rec['EnZ_name']
        frame.loc[keep, 'en_zone_id'] = int(rec['EnZ'])
        frame.loc[keep, 'en_zone_name'] = ZONE_NAMES[rec['EnZ_name']]
    for j, rec in enumerate(s_records):
        keep = sm[:, j] & (sm.sum(axis=1) == 1) & valid
        frame.loc[keep, 'en_stratum'] = rec['EnS_name']
        if not (frame.loc[keep, 'en_zone'] == rec['EnZ_name']).all():
            raise ValueError('EnS and EnZ polygons disagree at a reference point')
    # Retain and quantify the effect of geometry validation on assignments.
    for stem, polygons, membership, audit in [
        ('enz_v8', z_polygons, zm, z_audit), ('ens_v8', s_polygons, sm, s_audit)
    ]:
        originals = [shape(s.__geo_interface__) for s in shapefile.Reader(str(directory / stem)).shapes()]
        original_membership = _membership(points, originals)
        changed = np.any(original_membership != membership, axis=1)
        if changed.any():
            raise ValueError(f'Geometry validation changes point membership: {stem}')
    for i in np.flatnonzero(valid & (zm.sum(axis=1) == 0)):
        distances = np.array([polygon.distance(points[i]) for polygon in z_polygons])
        zone_index = min(range(len(z_records)), key=lambda j: (distances[j], int(z_records[j]['EnZ'])))
        rec = z_records[zone_index]
        candidates = [j for j, stratum in enumerate(s_records) if stratum['EnZ_name'] == rec['EnZ_name']]
        stratum_index = min(candidates, key=lambda j: (s_polygons[j].distance(points[i]), int(s_records[j]['EnS'])))
        frame.loc[frame.index[i], ['en_zone', 'en_zone_id', 'en_zone_name', 'en_zone_status',
            'en_zone_assignment', 'en_zone_distance_m', 'en_stratum']] = [rec['EnZ_name'], int(rec['EnZ']),
            ZONE_NAMES[rec['EnZ_name']], 'assigned', 'nearest_polygon', float(distances[zone_index]),
            s_records[stratum_index]['EnS_name']]
    return frame, {'zones': z_audit, 'strata': s_audit,
        'point_membership_changes_after_make_valid': 0,
        'geometry_crs_wkt': crs.to_wkt(), 'geometry_crs_epsg': crs.to_epsg()}
