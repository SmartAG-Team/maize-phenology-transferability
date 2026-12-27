"""Source-aware point-stage extraction and auditable monotone Iowa proxies."""

from dataclasses import dataclass

import hashlib

import re

import numpy as np

import pandas as pd

from pyproj import Transformer

COLUMNS = ['site', 'lat', 'lon', 'year', 'planting_date', 'GSDateFinal', 'CropStage']

COMBINED_COLUMNS = ['site', 'lat', 'lon', 'year', 'planting_date', 'observation_date', 'stage', 'source']

EXCLUDED_STAGES = frozenset(['PRE', 'POST', *[f'V{i}' for i in range(10, 19)]])

@dataclass(frozen=True)
class StageChoice:
    value: float
    source: str
    priority: int
    note: str = ''

def _number(value, *, range_upper=False):
    text = str(value).strip().strip("'\"")
    match = re.fullmatch(r'(\d+(?:\.\d+)?)(?:\.[MF])?', text, flags=re.I)
    if match:
        x = float(match[1])
        return x if 0 <= x <= 99 else None
    match = re.fullmatch(r'(\d+(?:\.\d+)?)\s*[-–]\s*(\d+(?:\.\d+)?)', text)
    if range_upper and match:
        low, high = map(float, match.groups())
        return high if 0 <= low <= high <= 99 else None
    return None

def derive_stage(row):
    """Select only fields belonging to the dated event represented by this row."""
    kind = row.get('RecordType', '')
    if kind == 'Planting':
        return None
    if kind == 'Eval':
        for fields in [('CropStageMaxEvalFinal', 'CropStageMaxEval2Final'),
                ('CropStageMaxEvalRaw', 'CropStageMaxEval2Raw')]:
            available = [(v, field) for field in fields
                if (v := _number(row.get(field, ''), range_upper=True)) is not None]
            if available:
                value, field = max(available, key=lambda pair: pair[0])
                return StageChoice(value, field, 1, 'Maximum of available evaluation maximum fields')
        mean = _number(row.get('CropStageMeanEvalRaw', ''))
        if mean is not None:
            return StageChoice(mean, 'CropStageMeanEvalRaw', 2)
        majority = _number(row.get('CropStageMajorEvalFinal', ''))
        if majority is not None:
            return StageChoice(majority, 'CropStageMajorEvalFinal', 3,
                'Provider final major/mean stage; original mean retained in audit')
        upper = _number(row.get('CropStageMeanEvalRaw', ''), range_upper=True)
        if upper is not None:
            return StageChoice(upper, 'CropStageMeanEvalRaw', 3,
                'Upper endpoint of reported mean interval; approximate point selection')
    if kind == 'App':
        for field in ['CropStageAppFinal', 'CropStageAtAppRaw']:
            value = _number(row.get(field, ''), range_upper=True)
            if value is not None:
                return StageChoice(value, field, 4, 'Stage associated with the application date')
    value = _number(row.get('GSFinal', ''))
    if value is not None and kind in ['App', 'Eval']:
        return StageChoice(value, 'GSFinal', 5, 'Final dated stage fallback when the preferred fields are unavailable')
    return None

def map_iowa(bbch):
    """Explicit point proxies; PRE/POST retain stages outside Iowa's VE–R6 span."""
    value = float(bbch)
    if not np.isfinite(value) or not 0 <= value <= 99:
        raise ValueError('A finite BBCH score between 0 and 99 is required')
    if value < 9:
        label, rank, note = 'PRE', -1, 'Pre-emergence boundary state; not an Iowa leaf-collar stage'
    elif value < 13:
        label, rank, note = 'VE', 0, 'Emergence/early leaf proxy before the first collared-leaf anchor'
    elif value < 30:
        rank = min(7, max(1, int(np.floor(value - 12 + .5))))
        label, note = f'V{rank}', 'Approximate ARVALIS leaf-count correspondence; BBCH 13≈V1, 16≈V4; BBCH 19 is right-censored'
    elif value < 40:
        rank = int(np.floor(value + .5)) - 22
        label, note = f'V{rank}', 'User-approved ordered stem-elongation proxy V8–V17; node count does not identify leaf-collar count'
    elif value < 51:
        label, rank, note = 'V18', 18, 'Nonstandard/transition BBCH code assigned a provisional late-vegetative point'
    elif value < 61:
        label, rank, note = 'VT', 30, 'Tassel-emergence proxy; full Iowa tassel emergence is not confirmed'
    elif value < 71:
        label, rank, note = 'R1', 31, 'Flowering proxy; male anthesis or ear emergence does not establish female silking'
    elif value < 73:
        label, rank, note = 'R2', 32, 'Blister-stage correspondence'
    elif value < 83:
        label, rank, note = 'R3', 33, 'Milk/kernel-development point proxy'
    elif value < 85:
        label, rank, note = 'R4', 34, 'Early-dough point proxy'
    elif value < 87:
        label, rank, note = 'R5', 35, 'Approximate late-dough/dent correspondence; a recorded dent is not established'
    elif value < 90:
        label, rank, note = 'R6', 36, 'Physiological/full-maturity proxy; full ripeness is later than black-layer onset'
    else:
        label, rank, note = 'POST', 40, 'Senescence/harvest boundary state; physiological maturity is not inferred'
    return dict(label=label, rank=rank, conversion_flag=True, conversion_note=note,
        outside_iowa_scale=label in ['PRE', 'POST'])

def rank_label(rank):
    rank = int(rank)
    if rank == -1:
        return 'PRE'
    if rank == 0:
        return 'VE'
    if 1 <= rank < 30:
        return f'V{rank}'
    return {30: 'VT', 31: 'R1', 32: 'R2', 33: 'R3', 34: 'R4', 35: 'R5', 36: 'R6', 40: 'POST'}[rank]

def _monotone(frame):
    frame = frame.sort_values(['site', 'year', 'planting_date', 'GSDateFinal', 'Iowa_rank_raw'],
        kind='stable', na_position='last').reset_index(drop=True)
    frame['Iowa_rank'] = frame.groupby(['site', 'year', 'planting_date'], dropna=False).Iowa_rank_raw.cummax()
    frame['monotonic_adjusted'] = frame.Iowa_rank.ne(frame.Iowa_rank_raw)
    frame['CropStage'] = frame.Iowa_rank.map(rank_label)
    delta = frame.groupby(['site', 'year', 'planting_date'], dropna=False).Iowa_rank.diff()
    assert delta.dropna().ge(0).all()
    return frame

def _recover_unique(values, keys, eligible):
    candidates = pd.DataFrame(dict(key=keys, value=values))
    candidates = candidates[eligible & candidates.value.ne('')]
    unique = candidates.groupby('key').value.agg(lambda s: sorted(set(s)))
    lookup = unique[unique.map(len).eq(1)].str[0]
    replacement = keys.map(lookup)
    used = values.eq('') & replacement.notna() & eligible
    return values.mask(used, replacement), used

def prepare(raw):
    raw = raw.copy().fillna('')
    raw['source_row'] = np.arange(2, len(raw) + 2)
    choices = [derive_stage(row) for row in raw.to_dict('records')]
    raw['BBCH_selected'] = [c.value if c else np.nan for c in choices]
    raw['stage_source_field'] = [c.source if c else '' for c in choices]
    raw['stage_source_priority'] = [c.priority if c else 99 for c in choices]
    raw['stage_selection_note'] = [c.note if c else '' for c in choices]
    raw['source'] = 'C2D2'
    raw['GSDateFinal_original'] = raw.get('GSDateFinal', '')
    def series(name):
        return raw[name] if name in raw else pd.Series('', index=raw.index)
    original_group = series('RecordGroupID').astype(str)
    group_year = original_group + '|' + series('TrialYearRaw').astype(str)
    group_valid = original_group.ne('')
    grid, recovered = _recover_unique(series('Grid10km').astype(str), original_group, group_valid)
    raw['Grid10km_used'], raw['location_recovered_from_group'] = grid, recovered
    cultivar = series('CropCultivarRaw').astype(str).str.strip().str.upper()
    cultivar, recovered = _recover_unique(cultivar, group_year, group_valid)
    raw['cultivar_used'], raw['cultivar_recovered_from_group'] = cultivar, recovered
    planting = pd.to_datetime(series('PlantDateFinal'), format='%Y-%m-%d', errors='coerce')
    fallback = pd.to_datetime(series('PlantDateFormattedRaw'), format='%Y-%m-%d', errors='coerce')
    raw['planting_date_fallback'] = planting.isna() & fallback.notna()
    planting = planting.fillna(fallback)
    planting_text = planting.dt.strftime('%Y-%m-%d').fillna('')
    planting_text, recovered = _recover_unique(planting_text,
        group_year + '|' + grid + '|' + cultivar, group_valid)
    raw['planting_recovered_from_group'] = recovered
    planting = pd.to_datetime(planting_text, format='%Y-%m-%d', errors='coerce')
    raw['planting_date'] = planting.dt.strftime('%Y-%m-%d').fillna('')
    observation = pd.to_datetime(series('GSDateFinal'), format='%Y-%m-%d', errors='coerce')
    raw['GSDateFinal'] = observation.dt.strftime('%Y-%m-%d').fillna('')
    raw['year'] = planting.dt.year.fillna(pd.to_numeric(series('TrialYearRaw'), errors='coerce')).fillna(observation.dt.year).astype('Int64')
    coordinates = grid.str.extract(r'^10kmE(\d+)N(\d+)$').apply(pd.to_numeric, errors='coerce')
    raw['lon'], raw['lat'] = Transformer.from_crs(3035, 4326, always_xy=True).transform(
        coordinates[0].to_numpy() * 10000 + 5000, coordinates[1].to_numpy() * 10000 + 5000)
    cultivar_key = cultivar.map(lambda s: hashlib.sha256(s.encode()).hexdigest()[:8])
    raw['site'] = 'C2D2:' + series('RecordGroupID').astype(str) + ':' + grid.replace('', 'UNLOCATED') + ':' + cultivar_key
    raw['coordinate_basis'] = 'Reported EEA 10-km grid-cell centre; not field GPS'
    raw['observation_role'] = np.where(series('RecordType').eq('Planting'), 'planting_context', 'stage_at_visit')
    raw['days_after_planting'] = (observation - planting).dt.days
    raw['date_before_planting'] = raw.days_after_planting.lt(0)
    raw['within_367_day_window'] = raw.days_after_planting.between(0, 366)
    raw['planting_january1'] = raw.planting_date.str.endswith('-01-01')
    raw['valid_location'] = np.isfinite(raw.lat) & np.isfinite(raw.lon)
    raw['complete_dated_fields'] = raw.planting_date.ne('') & raw.GSDateFinal.ne('')
    has_stage = raw.BBCH_selected.notna()
    dated = has_stage & raw.GSDateFinal.ne('') & raw.year.notna()
    raw['table_status'] = np.select([dated, has_stage, series('RecordType').eq('Planting')],
        ['dated_stage', 'stage_missing_date_or_year', 'planting_context'], default='no_usable_dated_stage')
    keys = ['site', 'year', 'planting_date', 'GSDateFinal']
    candidates = raw[dated].copy()
    daily = candidates.sort_values(keys + ['stage_source_priority', 'BBCH_selected', 'source_row'],
        ascending=[True] * 4 + [True, False, True], kind='stable').drop_duplicates(keys).copy()
    maps = pd.DataFrame([map_iowa(v) for v in daily.BBCH_selected], index=daily.index)
    daily['Iowa_raw'] = maps.label
    daily['Iowa_rank_raw'] = maps['rank']
    daily['conversion_flag'] = maps.conversion_flag
    daily['conversion_note'] = maps.conversion_note
    daily['outside_iowa_scale'] = maps.outside_iowa_scale
    daily['source_records_on_date'] = candidates.groupby(keys, dropna=False).source_row.transform('size').loc[daily.index]
    daily = _monotone(daily)
    raw['selected_daily_source_row'] = raw.source_row.isin(daily.source_row)
    return dict(observations=daily[COLUMNS].copy(), daily_audit=daily,
        source_audit=raw, unresolved=raw[has_stage & ~dated].copy())

def prepare_dwd(dates, units):
    dates, units = dates.copy(), units.copy()
    units = units[units.get('source', pd.Series('DWD', index=units.index)).eq('DWD')]
    assert units.unit.is_unique
    fields = ['unit', 'site', 'year', 'sowing_date', 'latitude', 'longitude']
    frame = dates[['label_id', 'unit', 'head', 'observed']].merge(units[fields], on='unit', validate='many_to_one')
    assert len(frame) == len(dates)
    season = ['site', 'year', 'sowing_date']
    duplicated = units.duplicated(season, keep=False)
    split_units = set(units.loc[duplicated, 'unit'])
    frame['original_site'] = frame.site
    frame['site'] = 'DWD:' + frame.site.astype(str)
    split = frame.unit.isin(split_units)
    frame.loc[split, 'site'] += ':' + frame.loc[split, 'unit'].map(lambda s: hashlib.sha256(s.encode()).hexdigest()[:8])
    frame['planting_date'] = frame.sowing_date.astype(str)
    frame['GSDateFinal'] = (pd.to_datetime(frame.sowing_date) + pd.to_timedelta(frame.observed, unit='D')).dt.strftime('%Y-%m-%d')
    frame['lat'], frame['lon'] = frame.latitude, frame.longitude
    frame['source'] = 'DWD'
    frame['observation_role'] = 'stage_onset_date'
    frame['BBCH_selected'] = frame['head'].map(dict(enumerate([10, 31, 53, 61, 75, 83, 87])))
    maps = pd.DataFrame([map_iowa(v) for v in frame.BBCH_selected], index=frame.index)
    frame['Iowa_raw'], frame['Iowa_rank_raw'] = maps.label, maps['rank']
    frame['conversion_flag'], frame['conversion_note'] = maps.conversion_flag, maps.conversion_note
    frame['outside_iowa_scale'] = maps.outside_iowa_scale
    frame['coordinate_basis'] = 'Packaged DWD mapped observation coordinates'
    frame = _monotone(frame)
    return dict(observations=frame[COLUMNS].copy(), daily_audit=frame, source_audit=frame.copy())

def combine(dwd, c2d2):
    frames = []
    for source, result in [('DWD', dwd), ('C2D2', c2d2)]:
        frame = result['observations'].rename(columns={'GSDateFinal': 'observation_date', 'CropStage': 'stage'})
        frame['source'] = source
        frame['_rank'] = result['daily_audit'].Iowa_rank.to_numpy()
        frames.append(frame)
    frame = pd.concat(frames, ignore_index=True).sort_values(
        ['source', 'site', 'year', 'planting_date', 'observation_date', '_rank'], kind='stable').reset_index(drop=True)
    delta = frame.groupby(['source', 'site', 'year', 'planting_date'], dropna=False)._rank.diff()
    assert delta.dropna().ge(0).all()
    return frame[COMBINED_COLUMNS]

def first_stage_records(frame):
    """Annotate earliest stage dates and exclusions for the final table."""
    frame = frame.copy()
    keys = ['source', 'site', 'year', 'stage']
    order = frame.sort_values(['observation_date', 'planting_date'], kind='stable', na_position='last')
    retained = order.index[~order.duplicated(keys, keep='first')]
    frame['retained_first_stage'] = frame.index.isin(retained)
    frame['earliest_stage_date'] = frame.groupby(keys, dropna=False).observation_date.transform('min')
    frame['stage_excluded'] = frame.stage.isin(EXCLUDED_STAGES)
    planting = pd.to_datetime(frame.planting_date, errors='coerce')
    frame['sowing_date_outside_window'] = planting.notna() & ~planting.dt.month.between(3, 7)
    frame['retained_observation'] = frame.retained_first_stage & ~frame.stage_excluded & ~frame.sowing_date_outside_window
    assert not frame.loc[frame.retained_first_stage].duplicated(keys).any()
    return frame
