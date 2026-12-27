"""Prespecified, post-fit R1–R3 weather-exposure consequences on DWD onsets.

No fitted object is changed or unpickled. Threshold exceedance is a historical
weather indicator, not a diagnosis of crop injury, yield loss or future risk.
"""

from simulation.common.weather_store import open_native_inputs
from data_paths import release_directory

from data_paths import dataset_file, weather_directory, resolve_legacy_path

from simulation.provenance import verify_recorded_hash

from dataclasses import asdict

from pathlib import Path

import argparse

import hashlib

import json

import numpy as np

import pandas as pd

from . import STAGES, VERSION

from .data import BASE, ROOT, sha

from .day_metrics import clustered_estimates

from simulation.calibration import FAMILIES

from simulation.runner import archived_design as design, dump

PRIMARY_THRESHOLD = 30

THRESHOLDS = (25, 30, 35)

START, END = STAGES.index('R1'), STAGES.index('R3')

def integrate_windows(tmax, start, end, thresholds=THRESHOLDS):
    """Integrate daily weather with fractional [start,end) overlap weights."""
    tmax = np.asarray(tmax, float)
    start, end = np.asarray(start, float), np.asarray(end, float)
    if tmax.ndim != 2 or start.shape != (len(tmax),) or end.shape != start.shape:
        raise ValueError('Aligned weather rows and window boundaries required')
    if (not np.isfinite(tmax).all() or not np.isfinite(start).all() or not np.isfinite(end).all()
            or np.any(start < 0) or np.any(end < start) or np.any(end > tmax.shape[1])):
        raise ValueError('Invalid or out-of-weather window; no boundary clipping is allowed')
    q = np.arange(tmax.shape[1], dtype=float)[None, :]
    weight = np.maximum(0., np.minimum(q + 1., end[:, None]) - np.maximum(q, start[:, None]))
    duration = end - start
    mean = np.divide((weight * tmax).sum(1), duration,
                     out=np.full(len(tmax), np.nan), where=duration > 0)
    return dict(duration=duration, mean_tmax=mean,
                **{f'hot_{threshold:g}': (weight * (tmax >= threshold)).sum(1)
                   for threshold in thresholds})

def observed_windows(labels):
    """Return positive paired DWD provider intervals without repairing dates."""
    dwd = labels[labels.source.eq('DWD') & labels.observation_role.eq('stage_onset_date')]
    pair = dwd[dwd.stage.isin(['R1', 'R3'])]
    if pair.duplicated(['u', 'stage']).any():
        raise ValueError('Duplicate observed R1 or R3 onset in the same DWD unit')
    wide = pair.pivot(index='u', columns='stage', values='elapsed_days').reindex(columns=['R1', 'R3'])
    wide = wide.dropna().rename(columns={'R1': 'observed_start', 'R3': 'observed_end'})
    values = wide.to_numpy(float)
    invalid = (~np.isfinite(values).all(1) | (values[:, 0] < 0)
               | (values[:, 1] < values[:, 0]) | (values[:, 1] > 367))
    if invalid.any():
        raise ValueError(f'Invalid observed R1–R3 onset order/window: {int(invalid.sum())} units; '
                         f'unit indices {wide.index[invalid].tolist()[:20]}')
    return wide[wide.observed_end > wide.observed_start].copy()

def common_windows(schedules, horizon):
    """Require finite, strictly ordered in-weather R1/R3 for all five models."""
    available = {}
    for family, values in schedules.items():
        values = np.asarray(values, float)
        start, end = values[:, START], values[:, END]
        available[family] = (np.isfinite(start) & np.isfinite(end)
                             & (start >= 0) & (end > start) & (end <= horizon))
    return np.logical_and.reduce(list(available.values())), available

def score_errors(frame, errors, families=FAMILIES, replicates=2000):
    """Paired unit-level exposure errors and cell-clustered uncertainty."""
    errors = np.asarray(errors, float)
    if errors.shape != (len(frame), len(families)) or not np.isfinite(errors).all():
        raise ValueError('Shared finite errors for every model are required')
    beta = families.index('nonlinear_T') if 'nonlinear_T' in families else families.index('beta')
    mlp = families.index('residual_MLP') if 'residual_MLP' in families else families.index('mlp')
    values = np.column_stack([abs(errors), errors,
                              abs(errors[:, mlp]) - abs(errors[:, beta]),
                              errors[:, mlp] - errors[:, beta]])
    estimates = clustered_estimates(frame, values, replicates=replicates)
    rows = []
    for k, metric in enumerate(['exposure_mae_days', 'exposure_bias_days']):
        rows.extend(dict(family=family, metric=metric, **estimates[k * len(families) + j])
                    for j, family in enumerate(families))
    rows.extend(dict(family='mlp_minus_beta', metric=metric, **estimates[2 * len(families) + j])
                for j, metric in enumerate(['paired_exposure_mae_days', 'paired_exposure_bias_days']))
    return pd.DataFrame(rows)

def verified_weather(path, expected_sha256):
    """Verify the frozen forcing before exposing Tmax channel one in Celsius."""
    if not verify_recorded_hash(path, expected_sha256):
        raise ValueError('Frozen raw weather checksum differs')
    with open_native_inputs(path) as archive:
        raw, lengths = archive['raw'], archive['lengths']
    if raw.ndim != 3 or raw.shape[2] != 3 or not np.isfinite(raw).all():
        raise ValueError('Invalid frozen raw weather dimensions or values')
    if np.any(raw[:, :, 0] > raw[:, :, 1]):
        raise ValueError('Minimum/maximum weather channels are reversed')
    if not np.all(lengths == raw.shape[1]):
        raise ValueError('Exposure requires complete frozen weather windows')
    return raw[:, :, 1], lengths

def write_plot_data(path, frame):
    """Preserve exact archived float32 values in independently reusable CSVs."""
    path = Path(path)
    frame = frame.copy()
    for column in frame.select_dtypes(include=['float32']).columns:
        frame[column] = frame[column].astype(np.float64)
    frame.to_csv(path, index=False,
                 compression={'method': 'gzip', 'mtime': 0} if path.name.endswith('.gz') else None)

def _prespecified_design(replicates):
    return dict(analysis='Historical DWD flowering-to-milk weather-exposure consequence of frozen test stage timing',
        version=VERSION, primary_window='[DWD BBCH 61 male-flowering proxy (Iowa R1), DWD BBCH 75 milk (Iowa R3))',
        primary_threshold_c=PRIMARY_THRESHOLD, sensitivity_thresholds_c=[25, 35],
        primary_exposure='Fractionally weighted count of daily Tmax >= 30 °C, in days',
        overlap_weight='max(0, min(q+1,end)-max(q,start)); q is integer day after recorded sowing',
        window_closedness='Left closed, right open; boundaries remain continuous',
        weather_channel='raw[:, :, 1]: ERA5-Land daily Tmax in degrees Celsius',
        primary_metric='MAE of simulated minus observed-window threshold-exposure days',
        bias='Simulated exposure minus observed-window exposure; positive means excess hot-day exposure',
        sources='DWD Germany only; provider-dated male-flowering and milk stages; no C2D2 inferred onsets',
        common_support='Identical units with paired observed dates and finite, strictly ordered, in-weather windows for all five models',
        protocols='Five spatial test folds pooled; separate later-period tests from 2011 and 2016',
        cases=[asdict(case) | dict(case=case.name) for case in design() if case.protocol != 'random'],
        bootstrap_replicates=replicates, bootstrap_unit='Whole weather-grid cell; all years and models kept together',
        bootstrap_seed=17029, intervals='95% percentile; conditional on fixed fits, folds and threshold definitions',
        paired_comparison='MLP minus Beta exposure MAE on the common cohort using the same cluster draws',
        descriptive_metrics=['Observed and simulated window duration', 'Window mean Tmax'],
        example_selection='Among common spatial DWD units, maximum observed unique-stage coverage, '
            'then nearest median reference MAT among maximum-coverage candidates, then unit identifier',
        exclusions='Missing observed R1/R3 pair; any model window missing, tied, reversed or out of weather range',
        zero_length_observed_window='Exclude intrinsically zero-duration intervals and retain original dates in an explicit audit',
        reversed_observed_window='Stop and report; do not repair provider onset dates',
        interpretation='Threshold exposure indicator only; no heat-damage, yield or future-projection inference',
        definition_fixed_before_outcome_computation=True)

def _replay_example_weather(base, row, tmax, manifest, inputs):
    sow = pd.Timestamp(row.sowing_date)
    expected_days = pd.date_range(sow, periods=len(tmax)).to_numpy(dtype='datetime64[D]').astype('int64')
    native = {}
    for year in range(sow.year, (sow + pd.Timedelta(days=len(tmax)-1)).year + 1):
        path = (weather_directory(base) / 'daily' / f'{year}.npz')
        if not path.exists():
            from simulation.common.weather_store import read_year,store_path,source_receipts
            import h5py
            days,temperature,cells,digest=read_year(store_path('historical'),year)
            expected=[v for k,v in manifest['weather_input_sha256'].items()
                if resolve_legacy_path(k).parent.name=='daily' and resolve_legacy_path(k).name==path.name]
            with h5py.File(store_path('historical'),'r') as store:receipt=source_receipts(store)[str(year)]
            if expected!=[digest] or receipt['npz_sha256']!=digest:raise ValueError('Example native weather checksum replay differs')
            at=np.flatnonzero(cells==str(row.weather_cell))
            if len(at)!=1:raise ValueError('Example native weather cell is absent or duplicated')
            values=temperature[at[0],:,1]
            native.update({int(d):float(v) for d,v in zip(days.astype('int64'),values) if np.isfinite(v)})
            inputs[str(path)]=digest
            continue
        receipt_path = path.with_suffix('.json')
        digest = sha(path)
        receipt = json.loads(receipt_path.read_text())
        # A cleaned release retains the original source manifest for copied
        # weather. Bind the daily/year identity and exact bytes across releases.
        expected = [v for k, v in manifest['weather_input_sha256'].items()
                    if resolve_legacy_path(k).parent.name == 'daily'
                    and resolve_legacy_path(k).name == path.name]
        if expected != [digest] or receipt['npz_sha256'] != digest:
            raise ValueError('Example native weather checksum replay differs')
        inputs[str(path)], inputs[str(receipt_path)] = digest, sha(receipt_path)
        with np.load(path, allow_pickle=False) as source:
            at = np.flatnonzero(source['cells'].astype(str) == str(row.weather_cell))
            if len(at) != 1:
                raise ValueError('Example native weather cell is absent or duplicated')
            valid = source['valid'][at[0]]
            values = source['temperature'][at[0], :, 1]
            native.update({int(d): float(v) for d, v, good in zip(source['dates'], values, valid) if good})
    replay = np.array([native.get(int(day), np.nan) for day in expected_days], dtype=np.float32)
    np.testing.assert_array_equal(replay, tmax)
    return dict(complete=True, all_daily_Tmax_equal=True, unit=str(row.unit),
                weather_cell=str(row.weather_cell), days=len(tmax),
                Tmax_float32_sha256=hashlib.sha256(replay.tobytes()).hexdigest())

def run(base=BASE, replicates=2000):
    base = release_directory(base)
    destination = base / 'analysis'
    destination.mkdir(exist_ok=True)
    design_path = destination / 'exposure_design.json'
    spec = _prespecified_design(replicates)
    # This file is written before loading any observed window or exposure.
    dump(design_path, spec)
    paths = {name: (dataset_file(base, name)) for name in
             ['manifest.json', 'units.csv.gz', 'labels.csv.gz', 'native_inputs.npz']}
    manifest = json.loads(paths['manifest.json'].read_text())
    if manifest['version'] != VERSION:
        raise ValueError('Exposure requires the corrected frozen Beta release')
    inputs = {str(path): sha(path) for path in paths.values()}
    for name in ['units.csv.gz', 'labels.csv.gz']:
        if inputs[str(paths[name])] != manifest['output_sha256'][name]:
            raise ValueError('Frozen exposure input checksum differs: ' + name)
    tmax, lengths = verified_weather(paths['native_inputs.npz'], manifest['output_sha256']['native_inputs.npz'])
    units = pd.read_csv(paths['units.csv.gz'], low_memory=False).set_index('u', drop=False)
    labels = pd.read_csv(paths['labels.csv.gz'], low_memory=False)
    dwd_pair = labels[labels.source.eq('DWD') & labels.stage.isin(['R1', 'R3'])]
    paired_dates = dwd_pair.pivot(index='u', columns='stage', values='elapsed_days').dropna()
    tied_ids = paired_dates.index[paired_dates.R1.eq(paired_dates.R3)]
    audit = units.loc[tied_ids, ['u', 'unit', 'year', 'sowing_date', 'weather_cell']].copy()
    for stage in ['R1', 'R3']:
        facts = dwd_pair[dwd_pair.stage.eq(stage)].set_index('u')
        for column in ['elapsed_days', 'observation_date', 'source_locator', 'conversion_note']:
            audit[stage + '_' + column] = facts.loc[tied_ids, column]
    audit['exclusion_reason'] = 'Zero-duration recorded flowering-to-milk interval; original dates unchanged'
    write_plot_data(destination / 'exposure_onset_audit.csv', audit.reset_index(drop=True))
    observed = observed_windows(labels)
    if not units.loc[observed.index, 'source'].eq('DWD').all():
        raise ValueError('Exposure observed window has a non-DWD unit')
    countries = sorted(units.loc[observed.index, 'country'].unique().tolist())
    if countries != ['DE']:
        raise ValueError('DWD exposure geographic scope differs from Germany: ' + str(countries))
    coverage = labels[labels.source.eq('DWD')].groupby('u').stage.nunique()
    frames, audits = [], []
    for case in [case for case in design() if case.protocol != 'random']:
        folder = base / 'fits' / case.name
        complete_path = folder / 'complete.json'
        receipt = json.loads(complete_path.read_text())
        if (not receipt['complete'] or receipt['case'] != asdict(case)
                or receipt['signature']['dataset_manifest_sha256'] != inputs[str(paths['manifest.json'])]):
            raise ValueError('Saved exposure schedule provenance differs: ' + case.name)
        inputs[str(complete_path)] = sha(complete_path)
        for name, digest in receipt['files'].items():
            path = folder / name
            if not verify_recorded_hash(path, digest):
                raise ValueError('Saved fitted artifact checksum differs: ' + str(path))
            inputs[str(path)] = digest
        with np.load(folder / 'stage_schedules.npz', allow_pickle=False) as archive:
            if tuple(archive['stage_order']) != STAGES or not pd.Index(archive['u']).is_unique:
                raise ValueError('Saved exposure schedule axes differ')
            target = pd.Index(archive['u'])
            eligible = observed.index[observed.index.isin(target)]
            at = target.get_indexer(eligible)
            schedules = {family: archive[family][at].copy() for family in FAMILIES}
        frame = units.loc[eligible, ['u', 'unit', 'source', 'country', 'weather_cell', 'year',
            'sowing_date', 'mat_c']].join(observed).reset_index(drop=True)
        frame['case'] = case.name
        frame['protocol'] = case.protocol + (f'_{case.cutoff}' if case.cutoff else '')
        frame['fold'], frame['cutoff'] = case.fold, case.cutoff
        common, available = common_windows(schedules, tmax.shape[1])
        frame['common_finite'] = common
        weather = tmax[frame.u.to_numpy(int)]
        obs_values = integrate_windows(weather, frame.observed_start, frame.observed_end)
        for metric, value in obs_values.items():
            frame['observed_' + metric] = value
        for family in FAMILIES:
            start, end = schedules[family][:, START], schedules[family][:, END]
            frame[family + '_start'], frame[family + '_end'] = start, end
            frame[family + '_window_available'] = available[family]
            valid = available[family]
            values = integrate_windows(weather[valid], start[valid], end[valid])
            for metric, value in values.items():
                frame[family + '_' + metric] = np.nan
                frame.loc[valid, family + '_' + metric] = value
                if metric.startswith('hot_'):
                    frame[family + '_' + metric + '_error'] = frame[family + '_' + metric] - frame['observed_' + metric]
            audits.append(dict(case=case.name, family=family,
                held_out_units=len(target), paired_DWD_onset_units=len(eligible),
                family_ordered_finite_windows=int(valid.sum()), common_units=int(common.sum()),
                missing_or_nonfinite=int((~np.isfinite(start) | ~np.isfinite(end)).sum()),
                tied=int((np.isfinite(start) & np.isfinite(end) & (end == start)).sum()),
                reversed=int((np.isfinite(start) & np.isfinite(end) & (end < start)).sum()),
                out_of_weather=int(((start < 0) | (end > tmax.shape[1])).sum())))
        frames.append(frame)
    predictions = pd.concat(frames, ignore_index=True)
    if predictions.duplicated(['protocol', 'u']).any():
        raise ValueError('A spatial test unit occurs in multiple pooled folds')
    scores, descriptives = [], []
    for protocol, group in predictions.groupby('protocol', sort=False):
        common = group[group.common_finite]
        if not len(common):
            raise ValueError('Empty all-model common exposure cohort: ' + protocol)
        for threshold in THRESHOLDS:
            errors = common[[f'{family}_hot_{threshold}_error' for family in FAMILIES]].to_numpy(float)
            estimate = score_errors(common, errors, list(FAMILIES), replicates)
            estimate['protocol'], estimate['threshold_c'] = protocol, threshold
            estimate['indicator'] = 'R1–R3 Tmax threshold-exposure count'
            estimate['unit'] = 'days'
            scores.append(estimate)
        for family in ['observed', *FAMILIES]:
            row = dict(protocol=protocol, family=family, units=len(common),
                       weather_cells=common.weather_cell.nunique())
            row.update({metric: float(common[family + '_' + metric].mean())
                        for metric in ['duration', 'mean_tmax', *[f'hot_{q}' for q in THRESHOLDS]]})
            row['hot_30_zero_fraction'] = float(common[family + '_hot_30'].eq(0).mean())
            descriptives.append(row)
    scores = pd.concat(scores, ignore_index=True)
    spatial = predictions[predictions.protocol.eq('spatial') & predictions.common_finite].copy()
    spatial['observed_stages'] = spatial.u.map(coverage)
    candidates = spatial[spatial.observed_stages.eq(spatial.observed_stages.max())].copy()
    median = float(candidates.mat_c.median())
    candidates['selection_distance'] = abs(candidates.mat_c - median)
    selected = candidates.sort_values(['selection_distance', 'unit']).iloc[0]
    u = int(selected.u)
    replay = _replay_example_weather(base, units.loc[u], tmax[u], manifest, inputs)
    example_weather = pd.DataFrame(dict(u=u, unit=selected.unit, case=selected.case,
        weather_cell=selected.weather_cell, day_after_sowing=np.arange(tmax.shape[1]),
        calendar_date=pd.date_range(selected.sowing_date, periods=tmax.shape[1]).strftime('%Y-%m-%d'),
        tmax_c=tmax[u], primary_threshold_c=PRIMARY_THRESHOLD))
    example_windows = pd.DataFrame([dict(u=u, unit=selected.unit, case=selected.case,
        family=family, start=float(selected['observed_start'] if family == 'observed' else selected[family + '_start']),
        end=float(selected['observed_end'] if family == 'observed' else selected[family + '_end']),
        duration=float(selected[family + '_duration']), mean_tmax_c=float(selected[family + '_mean_tmax']),
        **{f'hot_{q}_days': float(selected[f'{family}_hot_{q}']) for q in THRESHOLDS})
        for family in ['observed', *FAMILIES]])
    tables = [('exposure_predictions.csv.gz', predictions), ('exposure_scores.csv', scores),
              ('exposure_descriptives.csv', pd.DataFrame(descriptives)),
              ('exposure_cohort_audit.csv', pd.DataFrame(audits)),
              ('exposure_example_weather.csv', example_weather), ('exposure_example_windows.csv', example_windows)]
    for name, frame in tables:
        write_plot_data(destination / name, frame)
    outputs = {name: sha(destination / name) for name, _ in tables}
    inputs[str(design_path)] = sha(design_path)
    for path in [Path(__file__), Path(__file__).with_name('day_metrics.py'),
                 ROOT / 'code/observations/weather.py', ROOT / 'code/observations/weather_inputs.py']:
        inputs[str(path)] = sha(path)
    cohorts = predictions.groupby('protocol', sort=False).agg(
        eligible_units=('u', 'size'), common_units=('common_finite', 'sum')).reset_index()
    for protocol in cohorts.protocol:
        q = predictions[predictions.protocol.eq(protocol) & predictions.common_finite]
        cohorts.loc[cohorts.protocol.eq(protocol), 'weather_cells'] = q.weather_cell.nunique()
    cohorts['weather_cells'] = cohorts.weather_cells.astype(int)
    primary = scores[scores.threshold_c.eq(PRIMARY_THRESHOLD)]
    summary = dict(complete=True, version=VERSION, design=spec,
        recorded_DWD_R1_R3_pairs=len(paired_dates), positive_duration_recorded_pairs=len(observed),
        DWD_units=units.source.eq('DWD').sum().item(),
        observed_zero_duration_excluded=len(tied_ids), observed_reversed_count=int(paired_dates.R3.lt(paired_dates.R1).sum()),
        observed_window_invalid_count=0, cohort=cohorts.to_dict('records'),
        countries=countries, C2D2_inferred_onsets=0, saved_test_cases=7,
        primary_scores=primary.to_dict('records'),
        threshold_sensitivity_paired=scores[scores.family.eq('mlp_minus_beta')].to_dict('records'),
        example=dict(u=u, unit=str(selected.unit), case=str(selected.case), year=int(selected.year),
            observed_stages=int(selected.observed_stages), median_candidate_MAT_c=median,
            selected_MAT_c=float(selected.mat_c), error_blind_selection=True),
        example_weather_replay=replay,
        source_files=inputs, output_sha256={**outputs, 'exposure_onset_audit.csv': sha(destination / 'exposure_onset_audit.csv')},
        limitations=['DWD German provider-dated subset only; no European C2D2 onset validation',
            'DWD flowering-to-milk interval uses Iowa R1–R3 labels: BBCH 61 male flowering is a proxy, not exact female silking; BBCH 75 denotes milk',
            'Grid-cell Tmax and threshold-exposure counts do not measure canopy temperature or injury',
            'Intervals are conditional on fixed fits, folds and thresholds; no causal, yield or future inference'])
    dump(destination / 'exposure_summary.json', summary)
    print(json.dumps(dict(complete=True, cohort=summary['cohort'], example=summary['example'],
        primary_paired=primary[primary.family.eq('mlp_minus_beta')].to_dict('records'))), flush=True)
    return summary

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=BASE)
    parser.add_argument('--replicates', type=int, default=2000)
    args = parser.parse_args()
    run(args.output, args.replicates)
