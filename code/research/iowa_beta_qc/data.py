"""Audited assembly and whole-environment random validation groups."""

from data_paths import release_directory

from data_paths import dataset_file, dataset_files, observation_directory, weather_directory, resolve_legacy_path

from simulation.provenance import verify_recorded_hash

from pathlib import Path

import argparse

import hashlib

import json

import numpy as np

import pandas as pd

from pyproj import Transformer

from . import STAGES, VERSION

from observations.weather import native_cells

ROOT = Path(__file__).resolve().parents[3]

SOURCE = ROOT / 'data/phen_ob/dwd_c2d2_iowa_qc_20261029'

BASE = ROOT / 'data/simulation_results' / VERSION

def sha(path):
    path=resolve_legacy_path(path)
    if not path.is_file():
        from simulation.provenance import archived_digest
        return archived_digest(path)
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def dump(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')

def qualify(observations):
    frame = observations.copy().reset_index(drop=True)
    if not set(frame.stage) <= set(STAGES):
        raise ValueError('Only the seventeen retained Iowa stages are supported')
    if 'label_id' not in frame:
        frame['label_id'] = [f'iowa:{i:07d}' for i in range(len(frame))]
    planting = pd.to_datetime(frame.planting_date, errors='coerce')
    observed = pd.to_datetime(frame.observation_date, errors='coerce')
    frame['elapsed_days'] = (observed - planting).dt.days.astype(float)
    reason = pd.Series('', index=frame.index)
    def exclude(condition, name):
        reason.loc[condition & reason.eq('')] = name
    exclude(frame.lat.isna() | frame.lon.isna(), 'missing_coordinates')
    exclude(planting.isna(), 'missing_planting_date')
    exclude(observed.isna(), 'missing_observation_date')
    exclude(frame.elapsed_days.lt(0), 'observation_before_planting')
    exclude(frame.elapsed_days.gt(366), 'observation_after_day366')
    if 'trial_setting' in frame:
        exclude(frame.trial_setting.eq('nonfield'), 'explicit_nonfield_trial')
    frame['exclusion_reason'] = reason
    excluded = frame[reason.ne('')].copy()
    frame = frame[reason.eq('')].copy().reset_index(drop=True)
    frame['stage_index'] = frame.stage.map(dict(zip(STAGES, range(len(STAGES)))))
    frame['observation_role'] = np.where(frame.source.eq('DWD'), 'stage_onset_date', 'stage_at_visit')
    frame['record_group'] = np.where(frame.source.eq('C2D2'), frame.site.str.split(':').str[1], '')
    sequence = ['source', 'site', 'year', 'planting_date']
    units = frame[sequence + ['lat', 'lon', 'record_group']].drop_duplicates(sequence).reset_index(drop=True)
    units['u'] = np.arange(len(units), dtype=int)
    units['unit'] = [f'iowa:u{i:06d}' for i in range(len(units))]
    frame = frame.merge(units[sequence + ['u', 'unit']], on=sequence, validate='many_to_one', sort=False)
    units = units.rename(columns={'site': 'input_site', 'planting_date': 'sowing_date', 'lat': 'latitude', 'lon': 'longitude'})
    units = native_cells(units)
    units['site'] = units.source + ':' + units.weather_cell
    units['site_year'] = units.site + '|' + units.year.astype(str)
    units['random_group'] = random_groups(units)
    units['block'] = units.random_group
    transform = Transformer.from_crs(4326, 3035, always_xy=True)
    units['x_m'], units['y_m'] = transform.transform(units.weather_longitude, units.weather_latitude)
    units['spatial_block'] = (np.floor(units.x_m / 50000).astype(int).astype(str) + '_' +
        np.floor(units.y_m / 50000).astype(int).astype(str))
    for name in ['site', 'site_year', 'weather_cell', 'block', 'spatial_block']:
        frame[name] = frame.u.map(units.set_index('u')[name])
    return frame, units, excluded

def random_groups(units):
    nodes = units.weather_cell.astype(str) + '|' + units.year.astype(str)
    parent = {key: key for key in sorted(set(nodes))}
    def find(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key
    def union(first, second):
        a, b = find(first), find(second)
        if a != b:
            parent[max(a, b)] = min(a, b)
    c2 = units.source.eq('C2D2') & units.record_group.fillna('').ne('')
    linked = pd.DataFrame({'trial': units.loc[c2, 'record_group'].astype(str), 'node': nodes[c2]})
    for _, group in linked.groupby('trial'):
        values = group.node.tolist()
        for value in values[1:]:
            union(values[0], value)
    return nodes.map(lambda value: 'group:' + find(value)).to_numpy(str)

def random_split(units, fold=0, seed=17):
    if fold not in range(5):
        raise ValueError('Five random outer folds are supported')
    groups = np.array(sorted(units.random_group.unique()), dtype=object)
    np.random.default_rng(seed).shuffle(groups)
    target_groups = set(groups[np.arange(len(groups)) % 5 == fold])
    source_groups = groups[~np.isin(groups, list(target_groups))].copy()
    np.random.default_rng(seed + 100 + fold).shuffle(source_groups)
    tuning_groups = set(source_groups[:max(1, int(np.ceil(.2 * len(source_groups))))])
    target = units.u[units.random_group.isin(target_groups)].to_numpy(int)
    validation = units.u[units.random_group.isin(tuning_groups)].to_numpy(int)
    train = units.u[~units.random_group.isin(target_groups | tuning_groups)].to_numpy(int)
    return train, validation, target

def assign_study_zones(cells, destination):
    """Official EnZ study groups with explicit original-coverage provenance."""
    from observations import environmental_zones as en_zones
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    mapped, geometry_audit = en_zones.assign_en_zones(cells)
    if not mapped.en_zone_status.eq('assigned').all() or mapped.en_zone.fillna('').eq('').any():
        raise ValueError('Every qualified reference cell requires an unambiguous official EnZ assignment')
    mapped['zone'] = mapped.en_zone.astype(str)
    mapped.to_csv(destination / 'en_reference_cells.csv', index=False)
    dump(destination / 'en_zone_geometry_audit.json', geometry_audit)
    nearest = mapped[mapped.en_zone_assignment.eq('nearest_polygon')]
    dump(destination / 'en_zone_provenance.json', dict(dataset_title='The Environmental Stratification of Europe',
        version='EnSv8', dataset_doi='https://doi.org/10.7488/ds/2356',
        source_archive_sha256=en_zones.ZIP_SHA256, assignment_code_sha256=sha(en_zones.__file__),
        study_grouping='Official EnZ only; zone is the same string code as en_zone',
        reference_cells=len(mapped), directly_covered_cells=int(mapped.en_zone_assignment.eq('polygon').sum()),
        nearest_polygon_cells=len(nearest), zone_counts=mapped.en_zone.value_counts().to_dict(),
        nearest_polygon_records=nearest[['weather_cell', 'weather_latitude', 'weather_longitude',
            'en_zone', 'en_stratum', 'en_zone_original_status', 'en_zone_assignment', 'en_zone_distance_m']].to_dict('records'),
        assignment='Exact official polygon covers at weather-cell centers; uncovered valid points use nearest EnZ polygon in EPSG:3035, retaining original coverage, method and distance',
        climate_context='Continuous MAT and DTR retained without discretization or modification',
        split_groups='Weather-cell/year and original-trial connected groups unchanged'))
    return mapped

def prepare_from_source(base=BASE):
    """Reuse the current verified cohort; reconstruct explicit external working releases."""
    base = release_directory(base)
    if base==release_directory(BASE) and dataset_file(base,'manifest.json').is_file():
        return prepare(base)
    (base / 'input_audit').mkdir(parents=True, exist_ok=True)
    weather_directory(base).mkdir(parents=True, exist_ok=True)
    observations = pd.read_csv(SOURCE / 'phenology_observations.csv', low_memory=False)
    audit = pd.read_csv(SOURCE / 'observation_audit.csv.gz', low_memory=False)
    audit = audit[audit.retained_observation].reset_index(drop=True)
    assert len(observations) == len(audit)
    for name in ['source', 'site', 'year', 'observation_date', 'stage']:
        pd.testing.assert_series_equal(observations[name], audit[name], check_names=False, check_dtype=False)
    for name in ['source_locator', 'conversion_flag', 'conversion_note', 'monotonic_adjusted', 'Iowa_raw', 'BBCH_selected']:
        observations[name] = audit[name].to_numpy()
    raw = pd.read_csv(SOURCE / 'c2d2_source_audit.csv.gz', usecols=['ID', 'source_row', 'CountryFinal', 'SiteTypeRaw',
        'stage_source_field', 'RecordType', 'QualPlantDateChange'], low_memory=False).fillna('')
    raw['source_locator'] = 'ID=' + raw.ID.astype(str) + ';csv_line=' + raw.source_row.astype(str)
    raw['trial_setting'] = np.select([
        raw.SiteTypeRaw.str.contains('greenhouse|glasshouse|laboratory|indoor|growth chamber|pot trial', case=False, regex=True),
        raw.SiteTypeRaw.str.contains('field', case=False)], ['nonfield', 'field'], default='unspecified')
    keep = ['source_locator', 'CountryFinal', 'SiteTypeRaw', 'stage_source_field', 'RecordType', 'QualPlantDateChange', 'trial_setting']
    observations = observations.merge(raw[keep], on='source_locator', how='left', validate='one_to_one', sort=False)
    observations.loc[observations.source.eq('DWD'), 'CountryFinal'] = 'DE'
    observations.loc[observations.source.eq('DWD'), 'trial_setting'] = 'field'
    observations['country'] = observations.CountryFinal.fillna('UNK').replace('', 'UNK')
    observations['statistic'] = observations.stage_source_field.fillna('unknown').map(lambda s:
        'maximum' if 'Max' in s else 'replicate_mean' if 'Mean' in s else 'majority' if 'Major' in s else 'application' if 'App' in s else 'unknown')
    labels, units, excluded = qualify(observations)
    countries = labels.groupby('u').country.first()
    units['country'] = units.u.map(countries)
    labels.to_csv(base / 'input_audit/labels_preweather.csv.gz', index=False, compression={'method': 'gzip', 'mtime': 0})
    excluded.to_csv(base / 'input_audit/excluded_observations.csv.gz', index=False, compression={'method': 'gzip', 'mtime': 0})
    units.to_csv((weather_directory(base) / 'source_units_request.csv'), index=False)
    summary = dict(complete=True, source_rows=len(observations), admitted_preweather=len(labels), units=len(units),
        stages=list(STAGES), counts_by_source=labels.source.value_counts().to_dict(),
        excluded_reasons=excluded.exclusion_reason.value_counts().to_dict(),
        source_sha256=sha(SOURCE / 'phenology_observations.csv'),
        source_audit_sha256=sha(SOURCE / 'observation_audit.csv.gz'),
        input_code_sha256=sha(__file__), random_group='Weather-cell planting year, joined across repeated original C2D2 trial groups')
    dump(base / 'input_audit/preweather_verification.json', summary)
    print(json.dumps(summary), flush=True)
    return summary

def assemble_from_source(base=BASE):
    """Reuse current shared inputs; retain external legacy-assembly compatibility."""
    from observations.weather_inputs import _native_windows
    from observations.weather import reference_complete
    base = release_directory(base)
    if base==release_directory(BASE) and dataset_file(base,'manifest.json').is_file():
        return prepare(base)
    destination = (observation_directory(base))
    destination.mkdir(parents=True, exist_ok=True)
    units = pd.read_csv((weather_directory(base) / 'source_units_request.csv'), low_memory=False)
    labels = pd.read_csv(base / 'input_audit/labels_preweather.csv.gz', low_memory=False)
    climate = pd.read_csv((weather_directory(base) / 'site_annual_climate.csv'))
    climate['reference_complete'] = reference_complete(climate)
    units = units.merge(climate[['weather_cell', 'mat_c', 'dtr_c', 'reference_complete']],
        on='weather_cell', how='left', validate='many_to_one')
    raw, lengths, weather_paths = _native_windows(base, units)
    units['weather_days'] = lengths
    good = units.reference_complete.fillna(False) & units.weather_days.eq(367)
    rejected = units[~good].copy()
    rejected['exclusion_reason'] = np.where(~rejected.reference_complete.fillna(False),
        'incomplete_reference_climate', 'incomplete_daily_weather')
    rejected.to_csv(destination / 'excluded_units.csv', index=False)
    rejected_labels = labels[labels.unit.isin(rejected.unit)].copy()
    rejected_labels['exclusion_reason'] = rejected_labels.unit.map(rejected.set_index('unit').exclusion_reason)
    rejected_labels.to_csv(destination / 'weather_excluded_observations.csv.gz', index=False,
        compression={'method': 'gzip', 'mtime': 0})
    raw, lengths = raw[good.to_numpy()], lengths[good.to_numpy()]
    units = units[good].reset_index(drop=True)
    units['u'] = np.arange(len(units), dtype=int)
    labels = labels[labels.unit.isin(units.unit)].copy()
    labels['u'] = labels.unit.map(units.set_index('unit').u).astype(int)
    units['random_group'] = random_groups(units)
    units['block'] = units.random_group
    for name in ['site', 'site_year', 'weather_cell', 'block', 'spatial_block']:
        labels[name] = labels.u.map(units.set_index('u')[name])
    reference_cells = units[['weather_cell', 'mat_c', 'dtr_c', 'weather_latitude', 'weather_longitude']].drop_duplicates('weather_cell')
    en_cells = assign_study_zones(reference_cells, destination)
    zone_fields = ['en_zone', 'zone', 'en_stratum', 'en_zone_original_status',
        'en_zone_status', 'en_zone_assignment', 'en_zone_distance_m']
    en_lookup = en_cells.set_index('weather_cell')
    for name in zone_fields:
        units[name] = units.weather_cell.map(en_lookup[name])
    for name in zone_fields + ['country']:
        labels[name] = labels.u.map(units.set_index('u')[name])
    doy = pd.to_datetime(units.sowing_date).dt.dayofyear.to_numpy()
    context = np.column_stack([units.mat_c, units.dtr_c, np.sin(2 * np.pi * doy / 365.25),
        np.cos(2 * np.pi * doy / 365.25), raw[:, 0, 2]]).astype(np.float32)
    assert np.isfinite(raw).all() and np.isfinite(context).all() and (lengths == 367).all()
    dates = labels[labels.source.eq('DWD')].copy()
    dates['head'], dates['observed'] = dates.stage_index.astype(int), dates.elapsed_days
    visits = labels[labels.source.eq('C2D2')].copy()
    visits['visit_das'] = visits.elapsed_days
    visits['category_lower'] = visits.stage_index.astype(int) + 1
    visits['category_upper'] = visits.category_lower
    for name, frame in [('units', units), ('labels', labels), ('dates', dates), ('visits', visits)]:
        frame.to_csv(destination / f'{name}.csv.gz', index=False, compression={'method': 'gzip', 'mtime': 0})
    reference_cells = en_cells[list(reference_cells.columns) + ['en_zone', 'zone']]
    reference_cells.to_csv(destination / 'reference_cells.csv', index=False)
    dataset_file(base, 'native_inputs.npz').parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dataset_file(base, 'native_inputs.npz'), raw=raw, lengths=lengths, context=context)
    preweather = json.loads((base / 'input_audit/preweather_verification.json').read_text())
    weather_paths += [(weather_directory(base) / name) for name in
        ['site_annual_climate.csv', 'reference_manifest.json', 'manifest.json', 'requested_year_cells.json']
        if ((weather_directory(base) / name)).exists()]
    metadata = dict(complete=True, version=VERSION, source_rows=int(preweather['source_rows']), observations=len(labels),
        counts_by_source=labels.source.value_counts().to_dict(),
        DWD_dates=len(dates), C2D2_visits=len(visits), units=len(units),
        weather_cells=units.weather_cell.nunique(), countries=units.country.nunique(),
        stage_counts=labels.stage.value_counts().to_dict(), stage_order=list(STAGES),
        raw_shape=list(raw.shape), full_weather_days=367, sowing_origin='Recorded sowing is day zero',
        exact_date_stage_indices=sorted(dates['head'].unique().tolist()),
        visit_dates_are_not_onset_dates=True, random_groups=units.random_group.nunique(),
        environmental_zoning='Official EnSv8 EnZ; zone equals en_zone string',
        environmental_zone_counts=en_cells.en_zone.value_counts().to_dict(),
        environmental_reference_cells=len(reference_cells),
        nearest_polygon_reference_cells=int(en_cells.en_zone_assignment.eq('nearest_polygon').sum()),
        preweather_exclusions=preweather['excluded_reasons'],
        weather_excluded_observations=len(rejected_labels), weather_excluded_units=len(rejected),
        source_sha256=sha(SOURCE / 'phenology_observations.csv'),
        source_crosswalk_sha256=sha(SOURCE / 'bbch_iowa_crosswalk.csv'),
        source_verification_sha256=sha(SOURCE / 'verification.json'),
        weather_input_sha256={str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path): sha(path) for path in weather_paths},
        output_sha256={path.name: sha(path) for path in dataset_files(base) if path.is_file() and path.name != 'manifest.json'})
    dump(destination / 'manifest.json', metadata)
    print(json.dumps({key: value for key, value in metadata.items() if not key.endswith('sha256')}), flush=True)
    return metadata

PREVIOUS_BASE = ROOT / 'data/simulation_results/iowa_nonlinear_20261029'

EXPECTED_COHORT = dict(observations=220281, units=53049, weather_cells=4285, countries=22)

def prepare(base=BASE, source_base=None):
    """Build or verify the separately audited calendar-quality-control release."""
    if source_base is not None:
        raise ValueError('The parent release is fixed by the calendar-QC provenance')
    from .calendar_qc import prepare_release
    return prepare_release(base)

def assemble(base=BASE):
    """Assemble the independently audited calendar-quality-control cohort."""
    return prepare(base)

from simulation.common.data import load_dataset as load

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=BASE)
    parser.add_argument('--assemble', action='store_true')
    args = parser.parse_args()
    (assemble if args.assemble else prepare)(args.output)
