"""Translate simulated heat dose into the heat term of an external yield regression."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from simulation.common.climate import FUTURE, GCMS, HISTORICAL, _inputs
from simulation.common.weather_store import verify_store

from .two_model_config import CLIMATE, FAMILIES, OUT, ROOT, TRIAL
from .verification import sha


YEAR_GROUPS = (HISTORICAL, FUTURE, FUTURE)
PERIODS = ('historical', 'ssp245', 'ssp585')
WINDOWS = ('R1_R3', 'R1_R4')
SOURCE_DOI = '10.1088/1748-9326/10/3/034009'
THRESHOLD_C = 29.0
LOSS_PER_DEGREE_DAY = 0.025  # t/ha, magnitude of Butler and Huybers (2015), Eq. 4
OUTPUT = OUT / 'yield_sensitivity_20261121'
EVIDENCE_FILES = ('gcm_results.csv', 'ensemble_results.csv', 'paired_effects.csv',
                  'cell_support.csv', 'heat_dose_arrays.npz', 'stage_dates.npz')
BASE_CLIMATE = ROOT / 'data/simulation_results/iowa_ssp_20261030'
RESIDUAL_CLIMATE = TRIAL / 'climate'


def _integral(values, start, end):
    values, start, end = (np.asarray(x, dtype=float) for x in (values, start, end))
    if values.ndim != 2 or start.shape != (len(values),) or end.shape != start.shape:
        raise ValueError('Daily weather and window endpoints must have the same row axis')
    valid = (np.isfinite(start) & np.isfinite(end) & (start >= 0)
             & (end > start) & (end <= values.shape[1]) & np.isfinite(values).all(axis=1))
    daily = values[valid]
    prefix = np.column_stack((np.zeros(len(daily)), np.cumsum(daily, axis=1)))
    rows = np.arange(len(daily))
    bounds = np.column_stack((start[valid], end[valid]))
    day = np.floor(bounds).astype(int)
    edge = prefix[rows[:, None], day] + (bounds - day) * daily[
        rows[:, None], np.minimum(day, daily.shape[1] - 1)]
    result = np.full(len(values), np.nan)
    result[valid] = edge[:, 1] - edge[:, 0]
    return result


def heat_dose(tmax, start, end):
    """Sum degrees above 29 °C, weighted by fractional overlap with each day."""
    return _integral(np.maximum(np.asarray(tmax) - THRESHOLD_C, 0), start, end)


def _stage_dates(path, key, site_ids, forcing_hashes, signatures):
    receipt_path = path.with_suffix('.json')
    receipt = json.loads(receipt_path.read_text())
    digest = sha(path)
    if not receipt['complete'] or digest != receipt['sha256']:
        raise ValueError(f'Annual schedule differs from the saved receipt: {path}')
    source_hashes = receipt.get('climate_sha256', receipt['signature'].get('climate_sha256'))
    if source_hashes != forcing_hashes:
        raise ValueError(f'Annual schedule and daily forcing differ: {path}')
    signatures[str(path.relative_to(ROOT))] = digest
    signatures[str(receipt_path.relative_to(ROOT))] = sha(receipt_path)
    with np.load(path, allow_pickle=False) as saved:
        np.testing.assert_array_equal(site_ids, saved['weather_cell'])
        stages = saved['stage_order'].tolist()
        return saved[key][:, [stages.index(s) for s in ('R1', 'R3', 'R4')]]


def _regional_results(dose, sites, windows):
    period_mean = dose.mean(axis=2)
    masks = [('all', np.ones(len(sites), dtype=bool))]
    masks.extend((zone, sites.en_zone.eq(zone).to_numpy()) for zone in sorted(sites.en_zone.unique()))
    rows = []
    for index, scenario in enumerate(PERIODS[1:], start=1):
        for zone, mask in masks:
            baseline = np.take(period_mean[:, 0], np.flatnonzero(mask), axis=1).mean(axis=1)
            future = np.take(period_mean[:, index], np.flatnonzero(mask), axis=1).mean(axis=1)
            for gi, gcm in enumerate(GCMS):
                for fi, family in enumerate(FAMILIES):
                    for wi, window in enumerate(windows):
                        a, b = baseline[gi, fi, wi], future[gi, fi, wi]
                        rows.append(dict(scenario=scenario, zone=zone, gcm=gcm, family=family,
                            window=window, cells=int(mask.sum()), baseline_kdd=a, future_kdd=b,
                            kdd_change=b-a, additional_heat_loss_t_ha=LOSS_PER_DEGREE_DAY*(b-a)))
    gcm = pd.DataFrame(rows)
    keys = ['scenario', 'zone', 'window', 'family']
    ensemble = gcm.groupby(keys, sort=False).agg(
        cells=('cells', 'first'), baseline_kdd=('baseline_kdd', 'mean'),
        future_kdd=('future_kdd', 'mean'), kdd_change=('kdd_change', 'mean'),
        additional_heat_loss_t_ha=('additional_heat_loss_t_ha', 'mean'),
        gcm_min_t_ha=('additional_heat_loss_t_ha', 'min'),
        gcm_max_t_ha=('additional_heat_loss_t_ha', 'max')).reset_index()
    paired = gcm.pivot(index=['scenario', 'zone', 'window', 'gcm'],
        columns='family', values='additional_heat_loss_t_ha')
    effect = (paired['linear_MLP'] - paired['T']).rename('correction_effect_t_ha')
    correction = effect.groupby(level=['scenario', 'zone', 'window']).agg(
        ['mean', 'min', 'max']).reset_index()
    return gcm, ensemble, correction


def run(output=OUTPUT, *, archived_stages=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    input_files = (CLIMATE / 'site_support.csv', CLIMATE / 'heat_exposure_arrays.npz')
    proof = json.loads((CLIMATE / 'verification.json').read_text())
    signatures = {str(p.relative_to(ROOT)): sha(p) for p in input_files}
    for path in input_files:
        if signatures[str(path.relative_to(ROOT))] != proof['output_sha256'][path.name]:
            raise ValueError('Changed publication climate input: ' + str(path))
    sites = pd.read_csv(input_files[0])
    site_ids = sites.weather_cell.to_numpy(str)
    weather_path = ROOT / 'data/weather'
    for name in ('baseline.h5', 'ssp.h5'):
        verify_store(weather_path / name)
        signatures[f'data/weather/{name}'] = sha(weather_path / name)
    with np.load(input_files[1], allow_pickle=False) as saved:
        for key, expected in (('weather_cell', site_ids), ('families', FAMILIES),
                              ('gcms', GCMS), ('periods', PERIODS)):
            np.testing.assert_array_equal(saved[key], expected)
        threshold_index = saved['thresholds_c'].tolist().index(30.)
        old_hot_days = saved['exposure_d'][..., threshold_index]
    np.testing.assert_array_equal(sites.used_pair, np.isfinite(old_hot_days).all(axis=(0, 1, 2, 4)))
    stage_shape = (*old_hot_days.shape, 3)
    if archived_stages is None:
        stage_dates = np.full(stage_shape, np.nan, dtype=np.float32)
    else:
        archived_stages = Path(archived_stages)
        archived_proof = json.loads(archived_stages.with_name('verification.json').read_text())
        if sha(archived_stages) != archived_proof['outputs'][archived_stages.name]:
            raise ValueError('Archived stage-date extract differs from its receipt')
        signatures.update(archived_proof['inputs'])
        with np.load(archived_stages, allow_pickle=False) as saved:
            for key, expected in (('weather_cell', site_ids), ('families', FAMILIES), ('gcms', GCMS),
                                  ('periods', PERIODS), ('years', YEAR_GROUPS), ('stages', ('R1', 'R3', 'R4'))):
                np.testing.assert_array_equal(saved[key], expected)
            stage_dates = saved['stage_dates']
        if stage_dates.shape != stage_shape:
            raise ValueError('Archived stage-date extract has inconsistent dimensions')
    doses = np.full((*old_hot_days.shape, len(WINDOWS)), np.nan, dtype=float)
    hot_day_error = 0.0
    for gi, gcm in enumerate(GCMS):
        for pi, (period, years) in enumerate(zip(PERIODS, YEAR_GROUPS, strict=True)):
            for yi, year in enumerate(years):
                name = f'{gcm}_{period}_{year}.npz'
                raw, _, valid_weather, forcing_hashes = _inputs(gcm, period, year, sites, weather_path)
                if not valid_weather.all():
                    raise ValueError(f'Incomplete archived forcing: {name}')
                tmax = raw[..., 1]
                for fi, (folder, key) in enumerate(((BASE_CLIMATE / 'predictions', 'T'),
                        (RESIDUAL_CLIMATE / 'annual', 'stage_dates'))):
                    if archived_stages is None:
                        stage_dates[gi, pi, yi, :, fi] = _stage_dates(
                            folder / name, key, site_ids, forcing_hashes, signatures)
                    start, milk, dough = stage_dates[gi, pi, yi, :, fi].T
                    original = old_hot_days[gi, pi, yi, :, fi]
                    replay = _integral(tmax >= 30, start, milk)
                    np.testing.assert_allclose(replay, original, rtol=0, atol=5e-6, equal_nan=True)
                    hot_day_error = max(hot_day_error, float(np.max(np.abs(replay[sites.used_pair] - original[sites.used_pair]))))
                    for wi, endpoint in enumerate((milk, dough)):
                        doses[gi, pi, yi, :, fi, wi] = heat_dose(tmax, start, endpoint)
            print(f'Completed {gcm} {period}', flush=True)

    complete = sites.used_pair.to_numpy() & np.isfinite(doses).all(axis=(0, 1, 2, 4, 5))
    if not complete.any():
        raise ValueError('The two windows have no common eligible climate cells')
    main = sites.used_pair.to_numpy()
    main_doses = np.take(doses[..., :1], np.flatnonzero(main), axis=3)
    common_doses = np.take(doses, np.flatnonzero(complete), axis=3)
    main_tables = _regional_results(main_doses, sites[main], WINDOWS[:1])
    common_tables = _regional_results(common_doses, sites[complete], WINDOWS)
    gcm, ensemble, correction = (
        pd.concat([a.assign(support='published'), b.assign(support='both_windows')], ignore_index=True)
        for a, b in zip(main_tables, common_tables, strict=True))
    support = sites.assign(used_both_yield_windows=complete)
    for filename, table in (('gcm_results', gcm), ('ensemble_results', ensemble),
            ('paired_effects', correction), ('cell_support', support)):
        table.to_csv(output / f'{filename}.csv', index=False)
    np.savez_compressed(output / 'heat_dose_arrays.npz', kdd=np.take(doses, np.flatnonzero(main), axis=3),
        both_windows=complete[main], weather_cell=site_ids[main],
        families=np.array(FAMILIES), windows=np.array(WINDOWS),
        gcms=np.array(GCMS), periods=np.array(PERIODS), years=np.array(YEAR_GROUPS))
    np.savez_compressed(output / 'stage_dates.npz', stage_dates=stage_dates,
        weather_cell=site_ids, families=np.array(FAMILIES), stages=np.array(['R1', 'R3', 'R4']),
        gcms=np.array(GCMS), periods=np.array(PERIODS), years=np.array(YEAR_GROUPS))
    summary = dict(complete=True, source_doi=SOURCE_DOI, source_equation=4,
        source_phase='silking to doughing in predominantly rainfed US maize',
        threshold_c=THRESHOLD_C, heat_loss_t_ha_per_kdd=LOSS_PER_DEGREE_DAY,
        publication_cells=int(sites.used_pair.sum()), common_sensitivity_cells=int(complete.sum()),
        hot_day_replay_max_abs_error_d=hot_day_error,
        outputs={name: sha(output / name) for name in EVIDENCE_FILES}, inputs=signatures)
    (output / 'verification.json').write_text(json.dumps(summary, indent=2) + '\n')
    return ensemble, correction


def verify_outputs(folder=OUTPUT):
    folder = Path(folder)
    proof = json.loads((folder / 'verification.json').read_text())
    if not proof['complete'] or proof['source_doi'] != SOURCE_DOI:
        raise ValueError('Missing published yield sensitivity')
    for name in EVIDENCE_FILES:
        if sha(folder / name) != proof['outputs'][name]:
            raise ValueError(f'Changed yield sensitivity output: {name}')
    return proof


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--archived-stages', type=Path, help='Replay the selected stages supplied with the yield evidence')
    args = parser.parse_args()
    values, effects = run(args.output, archived_stages=args.archived_stages)
    print(values.query("zone == 'all'").to_string(index=False))
    print(effects.query("zone == 'all'").to_string(index=False))
