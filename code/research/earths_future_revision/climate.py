"""Conditional SSP timing and flowering-proxy-to-milk heat-exposure evidence.

All analyses preserve the original daily forcing and fitted schedules. A missing
arrival never receives a date or a zero exposure. Factorial sums of squares
describe this finite, dependent ensemble; they are not variance estimates for a
population of independent models.
"""
from pathlib import Path
import argparse
import hashlib
import itertools
import json

import numpy as np
import pandas as pd

from model.common.schema import FAMILIES, STAGES
from simulation.common.climate import GCMS, HISTORICAL, FUTURE, SCENARIOS

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / 'data/simulation_results/iowa_ssp_20261030'
OUT = ROOT / 'data/simulation_results/earths_future_revision_20261101/climate'
THRESHOLDS = (25., 30., 35.)
PERIODS = ('historical', 'ssp245', 'ssp585')
FAMILIES = tuple(FAMILIES)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, value):
    def native(x):
        if isinstance(x, (np.integer, np.floating)):
            return x.item()
        if isinstance(x, np.ndarray):
            return x.tolist()
        raise TypeError(type(x).__name__)
    Path(path).write_text(json.dumps(value, indent=2, default=native, allow_nan=False) + '\n')


def fractional_heat(tmax, start, end, thresholds=THRESHOLDS):
    """Fractional daily exceedance totals; invalid/missing windows return NaN."""
    tmax, start, end = (np.asarray(v, float) for v in (tmax, start, end))
    if tmax.ndim != 2 or start.shape != (len(tmax),) or end.shape != start.shape:
        raise ValueError('Aligned temperature and interval rows required')
    available = (np.isfinite(start) & np.isfinite(end) & (start >= 0)
                 & (end > start) & (end <= tmax.shape[1]) & np.isfinite(tmax).all(axis=1))
    result = np.full((len(tmax), len(thresholds)), np.nan)
    q = np.arange(tmax.shape[1])[None, :]
    overlap = np.maximum(0., np.minimum(q + 1, end[available, None])
                         - np.maximum(q, start[available, None]))
    for j, threshold in enumerate(thresholds):
        result[available, j] = (overlap * (tmax[available] >= threshold)).sum(axis=1)
    return result


def factorial_components(matrix):
    """Balanced GCM × phenology-model decomposition with an exact SS identity."""
    x = np.asarray(matrix, float)
    if x.ndim != 2 or min(x.shape) < 2 or not np.isfinite(x).all():
        raise ValueError('A finite balanced matrix with at least two levels per factor is required')
    grand = x.mean()
    gcm = x.mean(axis=1) - grand
    phenology = x.mean(axis=0) - grand
    interaction = x - grand - gcm[:, None] - phenology[None, :]
    parts = dict(gcm_ss=float(x.shape[1] * np.square(gcm).sum()),
                 phenology_ss=float(x.shape[0] * np.square(phenology).sum()),
                 interaction_ss=float(np.square(interaction).sum()),
                 total_ss=float(np.square(x - grand).sum()))
    if not np.isclose(parts['gcm_ss'] + parts['phenology_ss'] + parts['interaction_ss'],
                      parts['total_ss'], atol=1e-10, rtol=1e-12):
        raise AssertionError('Factorial sum-of-squares decomposition failed')
    for name in ('gcm', 'phenology', 'interaction'):
        parts[name + '_share'] = parts[name + '_ss'] / parts['total_ss'] if parts['total_ss'] else 0.
    parts['grand_mean_d'] = float(grand)
    return parts


def complete_support(schedules):
    """GCM × period × year × site × model × endpoint → site × model mask."""
    x = np.asarray(schedules)
    if x.ndim != 6:
        raise ValueError('Six explicitly aligned schedule axes required')
    return np.isfinite(x).all(axis=(0, 1, 2, 5))


def period_changes(schedules):
    """Return GCM × pathway × site × model × (R6, VT–R6) period changes."""
    x = np.asarray(schedules, float)
    if x.ndim != 6 or x.shape[1] != 3 or x.shape[-1] != 2:
        raise ValueError('Historical and two future periods, with VT and R6 endpoints, required')
    means = x.mean(axis=2)
    changes = means[:, 1:] - means[:, :1]
    result = np.stack((changes[..., 1], changes[..., 1] - changes[..., 0]), axis=-1)
    # An unresolved year invalidates that location/model's whole matched contrast.
    valid = np.isfinite(x).all(axis=(1, 2, 5))
    result = np.where(valid[:, None, :, :, None], result, np.nan)
    return result


def family_pathway_changes(schedules, scenario_index, family_index):
    """One model/pathway's GCM × site × endpoint changes, retaining all GCMs."""
    selected = np.take(np.asarray(schedules, float), [0, scenario_index + 1], axis=1)
    selected = np.take(selected, family_index, axis=4)
    means = selected.mean(axis=2)
    delta = means[:, 1] - means[:, 0]
    return np.stack((delta[..., 1], delta[..., 1] - delta[..., 0]), axis=-1)


def ensemble_matrix(changes, scenario_index, metric_index, site_mask):
    """Location means in a GCM × model matrix, with axes selected explicitly."""
    selected = np.take(np.take(changes, scenario_index, axis=1), metric_index, axis=-1)
    selected = np.compress(np.asarray(site_mask, bool), selected, axis=1)
    if not selected.shape[1] or not np.isfinite(selected).all():
        raise ValueError('Nonempty common finite locations required')
    return selected.mean(axis=1)


def beta_variant_schedules(raw, sites, parameters):
    """Predict using each location's original spatially held-out fold artifact."""
    from model.common.schedules import predict_thermal
    raw = np.asarray(raw, np.float32)
    if len(raw) != len(sites) or not set(sites.case).issubset(parameters):
        raise ValueError('Every location requires a corresponding held-out fold artifact')
    answer = np.full((len(sites), len(STAGES)), np.nan)
    for case in sites.case.unique():
        ids = np.flatnonzero(sites.case.eq(case).to_numpy())
        answer[ids] = predict_thermal(parameters[case], raw, np.full(len(sites), raw.shape[1]), ids)
    return answer


def season_endpoint(tmin, sowing_doy, year, threshold=-2.2):
    """Earlier of 31 December end and first post-July-1 Tmin threshold day.

    This screening window does not infer observed crop death: daily gridded air
    minima do not resolve crop-tissue temperature or duration of freezing.
    """
    tmin = np.asarray(tmin, float)
    sowing_doy = np.asarray(sowing_doy, int)
    if tmin.ndim != 2 or sowing_doy.shape != (len(tmin),) or not np.isfinite(tmin).all():
        raise ValueError('Aligned finite Tmin windows and sowing days required')
    year_days = pd.Timestamp(year, 12, 31).dayofyear
    july_day = pd.Timestamp(year, 7, 1).dayofyear
    q = np.arange(tmin.shape[1])[None, :]
    calendar_doy = sowing_doy[:, None] + q
    frost = (tmin <= threshold) & (calendar_doy >= july_day) & (calendar_doy <= year_days)
    first = np.where(frost.any(axis=1), frost.argmax(axis=1), np.inf)
    return np.minimum(first, year_days - sowing_doy + 1).astype(float)


def maturity_screen(arrivals, endpoint):
    """0 unresolved, 1 before screening endpoint, 2 on/after endpoint."""
    arrivals, endpoint = np.broadcast_arrays(np.asarray(arrivals, float), np.asarray(endpoint, float))
    result = np.zeros(arrivals.shape, np.int8)
    finite = np.isfinite(arrivals)
    result[finite & (arrivals >= 0) & (arrivals < endpoint)] = 1
    result[finite & ~((arrivals >= 0) & (arrivals < endpoint))] = 2
    return result


def _zone_masks(sites):
    yield 'all', np.ones(len(sites), bool)
    for zone in sorted(sites.en_zone.unique()):
        yield zone, sites.en_zone.eq(zone).to_numpy()


def _write_csv(path, frame):
    frame.to_csv(path, index=False, compression={'method': 'gzip', 'mtime': 0}
                 if str(path).endswith('.gz') else None)


def timing_analysis(source=SOURCE, out=OUT):
    """Audit retention and compare timing changes on declared matched supports."""
    source, out = Path(source), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    sites = pd.read_csv(source / 'sites.csv')
    with np.load(source / 'period_schedules.npz', allow_pickle=False) as a:
        if not np.array_equal(a['sites'], sites.weather_cell.to_numpy(str)):
            raise ValueError('Timing archive and site identities differ')
        family_at = [list(a['families']).index(f) for f in FAMILIES]
        x = a['schedules'][:, :, :, :, family_at, :].astype(float)
    support = complete_support(x)
    common = support.all(axis=1)
    without_linear = support[:, 1:].all(axis=1)
    changes = period_changes(x)
    sites_out = sites.copy()
    sites_out['complete_all_five'] = common
    sites_out['complete_without_linear'] = without_linear
    for fi, family in enumerate(FAMILIES):
        sites_out['complete_' + family] = support[:, fi]
    records, coverage = [], []
    for pi, period in enumerate(PERIODS):
        for fi, family in enumerate(FAMILIES):
            here = x[:, pi, :, :, fi, :]
            complete = np.isfinite(here).all(axis=(0, 1, 3))
            missing_vt = (~np.isfinite(here[..., 0])).sum(axis=(0, 1))
            missing_r6 = (~np.isfinite(here[..., 1])).sum(axis=(0, 1))
            records.append(pd.DataFrame(dict(weather_cell=sites.weather_cell, en_zone=sites.en_zone,
                period=period, family=family, complete_all_gcm_years=complete,
                missing_vt_gcm_years=missing_vt, missing_r6_gcm_years=missing_r6)))
            for zone, mask in _zone_masks(sites):
                coverage.append(dict(period=period, family=family, en_zone=zone,
                    sites=int(mask.sum()), complete_sites=int(complete[mask].sum()),
                    gcm_years=int(mask.sum() * here.shape[0] * here.shape[1]),
                    missing_vt_gcm_years=int(missing_vt[mask].sum()),
                    missing_r6_gcm_years=int(missing_r6[mask].sum())))
    _write_csv(out / 'timing_site_support.csv', sites_out)
    _write_csv(out / 'timing_retention_causes.csv.gz', pd.concat(records, ignore_index=True))
    _write_csv(out / 'timing_retention_by_zone.csv', pd.DataFrame(coverage))
    summary_rows, pair_rows, decomposition, ensembles = [], [], [], []
    metrics = ('R6_date_change', 'VT_R6_duration_change')
    with np.load(source / 'response_arrays.npz') as a:
        same_year = a['same_year'].astype(bool)
    for si, scenario in enumerate(SCENARIOS):
        scenario_support = complete_support(x[:, [0, si + 1]])
        for fi, family in enumerate(FAMILIES):
            cohorts = dict(original_all_periods_all_five=common,
                           same_calendar_year=common & same_year,
                           own_model_all_periods=support[:, fi],
                           own_model_matched_periods=scenario_support[:, fi],
                           all_five_matched_periods=scenario_support.all(axis=1))
            if fi:
                cohorts['without_linear_all_periods'] = without_linear
            for cohort, mask in cohorts.items():
                for zone, zonal in _zone_masks(sites):
                    use = mask & zonal
                    if not use.any():
                        continue
                    for ei, metric in enumerate(metrics):
                        values = changes[:, si, use, fi, ei]
                        # Scenario-specific support can include NaN in the other
                        # pathway; compute only the two periods being contrasted.
                        if cohort.endswith('matched_periods'):
                            raw_change = family_pathway_changes(x, si, fi)
                            values = raw_change[:, use, ei]
                        if not np.isfinite(values).all():
                            raise ValueError('Timing support and response finite masks disagree')
                        gcm_means = values.mean(axis=1)
                        summary_rows.append(dict(scenario=scenario, family=family, metric=metric,
                            cohort=cohort, en_zone=zone, sites=int(use.sum()),
                            mean_change_d=float(gcm_means.mean()), gcm_min_d=float(gcm_means.min()),
                            gcm_max_d=float(gcm_means.max())))
        for ia, ib in itertools.combinations(range(len(FAMILIES)), 2):
            use = scenario_support[:, ia] & scenario_support[:, ib]
            means = x[:, [0, si + 1]].mean(axis=2)
            delta = means[:, 1] - means[:, 0]
            values = np.stack((delta[..., 1], delta[..., 1] - delta[..., 0]), axis=-1)
            for ei, metric in enumerate(metrics):
                va, vb = values[:, use, ia, ei], values[:, use, ib, ei]
                pair_rows.append(dict(scenario=scenario, metric=metric, family_a=FAMILIES[ia],
                    family_b=FAMILIES[ib], sites=int(use.sum()), mean_a_d=float(va.mean()),
                    mean_b_d=float(vb.mean()), mean_b_minus_a_d=float((vb - va).mean()),
                    mean_absolute_local_difference_d=float(np.abs(vb - va).mean())))
        subsets = [('all_five', list(range(5)), False), ('without_linear', list(range(1, 5)), False),
                   ('shared_beta_group_mean', list(range(5)), True)]
        subsets += [('leave_out_' + f, [i for i in range(5) if i != j], False)
                    for j, f in enumerate(FAMILIES)]
        for label, indices, collapse in subsets:
            for zone, zonal in _zone_masks(sites):
                use = common & zonal
                if not use.any():
                    continue
                for ei, metric in enumerate(metrics):
                    matrix = ensemble_matrix(changes, si, ei, use)
                    if collapse:
                        matrix = np.column_stack((matrix[:, 0], matrix[:, 1:4].mean(axis=1), matrix[:, 4]))
                    else:
                        matrix = matrix[:, indices]
                    part = factorial_components(matrix)
                    decomposition.append(dict(scenario=scenario, metric=metric, en_zone=zone,
                        ensemble=label, sites=int(use.sum()), phenology_levels=matrix.shape[1], **part))
                    ensembles.append(dict(scenario=scenario, metric=metric, en_zone=zone,
                        ensemble=label, sites=int(use.sum()),
                        range_across_phenology_means_d=float(np.ptp(matrix.mean(axis=0))),
                        min_within_phenology_gcm_range_d=float(np.ptp(matrix, axis=0).min()),
                        max_within_phenology_gcm_range_d=float(np.ptp(matrix, axis=0).max())))
    _write_csv(out / 'timing_support_sensitivity.csv', pd.DataFrame(summary_rows))
    _write_csv(out / 'timing_pairwise_matched.csv', pd.DataFrame(pair_rows))
    _write_csv(out / 'timing_factorial_components.csv', pd.DataFrame(decomposition))
    _write_csv(out / 'timing_ensemble_sensitivity.csv', pd.DataFrame(ensembles))
    np.savez_compressed(out / 'timing_response_arrays.npz', response=changes.astype(np.float32),
        complete_by_model=support, complete_all=common, complete_without_linear=without_linear,
        weather_cell=sites.weather_cell.to_numpy(str), families=FAMILIES, gcms=GCMS, metrics=metrics)
    cause = (~support).sum(axis=0)
    return dict(all_sites=len(sites), complete_all_five=int(common.sum()),
        excluded_sites=int((~common).sum()), excluded_percent=float(100 * (~common).mean()),
        complete_without_linear=int(without_linear.sum()),
        incomplete_locations_by_family=dict(zip(FAMILIES, cause.tolist())),
        same_calendar_year_sites=int((common & same_year).sum()),
        source_sha256={str(source / name): sha(source / name) for name in
                       ('sites.csv', 'period_schedules.npz', 'response_arrays.npz')})


def exposure_arrays(source=SOURCE, out=OUT):
    """Replay every archived climate season, with resumable checked intermediates."""
    from simulation.common.climate import _inputs
    from simulation.common.weather_store import store_path, verify_store
    source, out = Path(source), Path(out)
    sites = pd.read_csv(source / 'sites.csv')
    annual = out / 'annual'
    annual.mkdir(parents=True, exist_ok=True)
    for kind in ('baseline', 'ssp'):
        verify_store(store_path(kind))
    arrays = np.full((5, 3, 20, len(sites), 5, 3), np.nan, np.float32)
    screens = np.zeros((5, 3, 20, len(sites), 5, 2), np.int8)
    endpoint = np.zeros((5, 3, 20, len(sites), 2), np.float32)
    source_hashes = {}
    for gi, gcm in enumerate(GCMS):
        for pi, period in enumerate(PERIODS):
            for yi, year in enumerate(HISTORICAL if pi == 0 else FUTURE):
                stem = f'{gcm}_{period}_{year}'
                prediction = source / 'predictions' / (stem + '.npz')
                prediction_receipt = json.loads(prediction.with_suffix('.json').read_text())
                digest = sha(prediction)
                if not prediction_receipt['complete'] or digest != prediction_receipt['sha256']:
                    raise ValueError('Changed source phenology schedule: ' + str(prediction))
                source_hashes[str(prediction)] = digest
                target, receipt = annual / (stem + '.npz'), annual / (stem + '.json')
                reusable = target.exists() and receipt.exists()
                if reusable:
                    info = json.loads(receipt.read_text())
                    reusable = (info.get('prediction_sha256') == digest
                                and info.get('method') == 'ef_heat_and_season_v1'
                                and info.get('sha256') == sha(target))
                if reusable:
                    with np.load(target) as a:
                        if not np.array_equal(a['weather_cell'], sites.weather_cell.to_numpy(str)):
                            raise ValueError('Cached exposure site ordering changed')
                        heat, screen, ends = a['heat_d'], a['maturity_screen'], a['screen_endpoint_d']
                else:
                    raw, _, valid, climate_hashes = _inputs(gcm, period, year, sites, ROOT / 'data/weather')
                    if not valid.all():
                        raise ValueError('Incomplete archived climate weather')
                    with np.load(prediction) as a:
                        if not np.array_equal(a['weather_cell'], sites.weather_cell.to_numpy(str)):
                            raise ValueError('Prediction site ordering changed')
                        if not np.array_equal(a['stage_order'], np.asarray(STAGES)):
                            raise ValueError('Prediction stage order changed')
                        heat = np.stack([fractional_heat(raw[:, :, 1], a[f][:, STAGES.index('R1')],
                                                         a[f][:, STAGES.index('R3')])
                                         for f in FAMILIES], axis=1).astype(np.float32)
                        ends = np.stack([season_endpoint(raw[:, :, 0], sites.sowing_doy.to_numpy(),
                                          year, threshold=t) for t in (-2.2, 0.)], axis=1).astype(np.float32)
                        screen = np.stack([maturity_screen(a[f][:, STAGES.index('R6'), None], ends)
                                           for f in FAMILIES], axis=1)
                        bounds = np.stack([a[f][:, [STAGES.index('R1'), STAGES.index('R3')]]
                                           for f in FAMILIES], axis=1)
                    np.savez_compressed(target, heat_d=heat, maturity_screen=screen,
                        screen_endpoint_d=ends, window_bounds_d=bounds,
                        weather_cell=sites.weather_cell.to_numpy(str), families=FAMILIES,
                        heat_threshold_c=THRESHOLDS, screen_threshold_c=(-2.2, 0.))
                    write_json(receipt, dict(complete=True, method='ef_heat_and_season_v1',
                        prediction_sha256=digest, climate_source_sha256=climate_hashes,
                        sha256=sha(target), gcm=gcm, period=period, year=year,
                        interval='Native flowering-proxy category R1 to milk category R3; not observed silking',
                        screen='Earlier of first Tmin threshold day on/after July1 and end of December31; never before sowing'))
                arrays[gi, pi, yi], screens[gi, pi, yi], endpoint[gi, pi, yi] = heat, screen, ends
            print('Exposure replay complete:', gcm, period, flush=True)
    np.savez_compressed(out / 'heat_exposure_arrays.npz', exposure_d=arrays,
        weather_cell=sites.weather_cell.to_numpy(str), families=FAMILIES, gcms=GCMS,
        periods=PERIODS, thresholds_c=THRESHOLDS)
    np.savez_compressed(out / 'season_screen_arrays.npz', maturity_screen=screens, endpoint_d=endpoint,
        weather_cell=sites.weather_cell.to_numpy(str), families=FAMILIES, gcms=GCMS,
        periods=PERIODS, thresholds_c=(-2.2, 0.),
        codes=np.asarray(['0=unresolved', '1=before_screen', '2=on_or_after_screen']))
    write_json(out / 'annual_sources.json', source_hashes)
    return arrays, screens, endpoint


def exposure_analysis(arrays, screens, source=SOURCE, out=OUT):
    """Matched future exposure changes, full denominators and regional rankings."""
    source, out = Path(source), Path(out)
    sites = pd.read_csv(source / 'sites.csv')
    support = np.isfinite(arrays).all(axis=(0, 1, 2, 5))
    all_five = support.all(axis=1)
    four = support[:, 1:].all(axis=1)
    with np.load(out / 'timing_response_arrays.npz') as a:
        r6_five, r6_four, timing_changes = a['complete_all'], a['complete_without_linear'], a['response']
    site_table = sites.copy()
    site_table['heat_complete_all_five'] = all_five
    site_table['heat_complete_four'] = four
    for fi, family in enumerate(FAMILIES):
        site_table['heat_complete_' + family] = support[:, fi]
    _write_csv(out / 'heat_site_support.csv', site_table)
    means = arrays.astype(float).mean(axis=2)
    gcm_rows, availability, season_rows, screen_sensitivity = [], [], [], []
    for gi, gcm in enumerate(GCMS):
        for pi, period in enumerate(PERIODS):
            for fi, family in enumerate(FAMILIES):
                for zone, zonal in _zone_masks(sites):
                    z = arrays[gi, pi, :, zonal, fi, 1]
                    availability.append(dict(gcm=gcm, period=period, family=family, en_zone=zone,
                        sites=int(zonal.sum()), site_years=int(zonal.sum() * 20),
                        finite_window_site_years=int(np.isfinite(z).sum()),
                        complete_20year_sites=int(np.isfinite(z).all(axis=1).sum())))
                    for ti, threshold in enumerate((-2.2, 0.)):
                        s = screens[gi, pi, :, zonal, fi, ti]
                        # Boolean site indexing moves site before the year axis.
                        season_rows.append(dict(gcm=gcm, period=period, family=family, en_zone=zone,
                            threshold_c=threshold, sites=int(zonal.sum()), site_years=int(s.size),
                            unresolved_site_years=int((s == 0).sum()),
                            before_screen_site_years=int((s == 1).sum()),
                            on_or_after_screen_site_years=int((s == 2).sum())))
    for si, scenario in enumerate(SCENARIOS):
        for fi, family in enumerate(FAMILIES):
            cohorts = dict(all_five_heat_complete=all_five,
                           own_model_heat_complete=support[:, fi],
                           R6_all_five_complete=r6_five & all_five)
            if fi:
                cohorts['four_model_heat_complete'] = four
                cohorts['R6_four_complete'] = r6_four & four
            for cohort, mask in cohorts.items():
                for zone, zonal in _zone_masks(sites):
                    use = mask & zonal
                    if not use.any():
                        continue
                    for ti, threshold in enumerate(THRESHOLDS):
                        historical = means[:, 0, use, fi, ti]
                        future = means[:, si + 1, use, fi, ti]
                        if not np.isfinite(historical).all() or not np.isfinite(future).all():
                            raise ValueError('Exposure cohort includes unresolved windows')
                        for gi, gcm in enumerate(GCMS):
                            gcm_rows.append(dict(gcm=gcm, scenario=scenario, family=family, cohort=cohort,
                                en_zone=zone, threshold_c=threshold, sites=int(use.sum()),
                                baseline_exposure_d=float(historical[gi].mean()),
                                future_exposure_d=float(future[gi].mean()),
                                change_d=float((future[gi] - historical[gi]).mean()),
                                fraction_sites_increasing=float((future[gi] > historical[gi]).mean())))
            for ti, threshold in enumerate((-2.2, 0.)):
                valid = (screens[:, :, :, :, fi, ti] == 1).all(axis=(0, 1, 2))
                for cohort, mask in [('own_model_before_screen_all_periods', valid),
                                     ('all_five_before_screen_all_periods',
                                      (screens[..., ti] == 1).all(axis=(0, 1, 2, 4)))]:
                    if not mask.any():
                        continue
                    values = timing_changes[:, si, mask, fi, :]
                    if not np.isfinite(values).all():
                        raise ValueError('Before-screen timing sensitivity has unresolved endpoint')
                    for ei, metric in enumerate(('R6_date_change', 'VT_R6_duration_change')):
                        v = values[..., ei].mean(axis=1)
                        screen_sensitivity.append(dict(scenario=scenario, family=family,
                            threshold_c=threshold, cohort=cohort, metric=metric, sites=int(mask.sum()),
                            mean_change_d=float(v.mean()), gcm_min_d=float(v.min()), gcm_max_d=float(v.max())))
    gcm = pd.DataFrame(gcm_rows)
    _write_csv(out / 'heat_gcm_responses.csv', gcm)
    _write_csv(out / 'heat_annual_availability.csv', pd.DataFrame(availability))
    _write_csv(out / 'season_screen_outcomes.csv', pd.DataFrame(season_rows))
    _write_csv(out / 'timing_before_screen_sensitivity.csv', pd.DataFrame(screen_sensitivity))
    keys = ['scenario', 'family', 'cohort', 'en_zone', 'threshold_c']
    summary = gcm.groupby(keys, sort=False).agg(sites=('sites', 'first'),
        baseline_exposure_d=('baseline_exposure_d', 'mean'),
        future_exposure_d=('future_exposure_d', 'mean'), change_d=('change_d', 'mean'),
        change_gcm_min_d=('change_d', 'min'), change_gcm_max_d=('change_d', 'max'),
        fraction_sites_increasing=('fraction_sites_increasing', 'mean'),
        increasing_gcms=('change_d', lambda v: int((v > 0).sum())),
        decreasing_gcms=('change_d', lambda v: int((v < 0).sum()))).reset_index()
    _write_csv(out / 'heat_ensemble_responses.csv', summary)
    ranks = gcm[gcm.en_zone.ne('all')].copy()
    rank_groups = ['gcm', 'scenario', 'family', 'cohort', 'threshold_c']
    ranks['future_exposure_rank'] = ranks.groupby(rank_groups).future_exposure_d.rank(method='min', ascending=False)
    ranks['exposure_change_rank'] = ranks.groupby(rank_groups).change_d.rank(method='min', ascending=False)
    _write_csv(out / 'heat_region_ranks.csv', ranks)
    risk_rows = []
    for (scenario, cohort, threshold), group in ranks.groupby(['scenario', 'cohort', 'threshold_c']):
        for zone, z in group.groupby('en_zone'):
            risk_rows.append(dict(scenario=scenario, cohort=cohort, threshold_c=threshold,
                en_zone=zone, model_gcm_combinations=len(z),
                highest_future_exposure_count=int(z.future_exposure_rank.eq(1).sum()),
                highest_exposure_increase_count=int(z.exposure_change_rank.eq(1).sum()),
                increasing_count=int(z.change_d.gt(0).sum()),
                min_future_exposure_rank=float(z.future_exposure_rank.min()),
                max_future_exposure_rank=float(z.future_exposure_rank.max())))
    _write_csv(out / 'heat_regional_robustness.csv', pd.DataFrame(risk_rows))
    # Denominator-preserving seasonal-screen summaries average all 100 GCM-years.
    season = pd.DataFrame(season_rows)
    seasonal = season.groupby(['period', 'family', 'en_zone', 'threshold_c'], sort=False).agg(
        sites=('sites', 'first'), site_years=('site_years', 'sum'),
        unresolved_site_years=('unresolved_site_years', 'sum'),
        before_screen_site_years=('before_screen_site_years', 'sum'),
        on_or_after_screen_site_years=('on_or_after_screen_site_years', 'sum')).reset_index()
    for name in ('unresolved', 'before_screen', 'on_or_after_screen'):
        seasonal[name + '_fraction'] = seasonal[name + '_site_years'] / seasonal.site_years
    _write_csv(out / 'season_screen_summary.csv', seasonal)
    return dict(all_sites=len(sites), complete_heat_all_five=int(all_five.sum()),
        complete_heat_four=int(four.sum()),
        complete_by_family=dict(zip(FAMILIES, support.sum(axis=0).tolist())),
        seasons=300, heat_thresholds_c=list(THRESHOLDS),
        screen_thresholds_c=[-2.2, 0.],
        screen_source='https://www.extension.purdue.edu/extmedia/nch/nch-57.html',
        screen_interpretation='Gridded daily-air seasonal screening, not validated crop death or suitability',
        window='Predicted flowering-proxy R1 to milk R3; not verified female silking',
        estimand='Equal 20-year period means, equal locations and equal five-GCM weights on explicitly matched cohorts')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--timing-only', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    timing = timing_analysis(args.source, args.output)
    if args.timing_only:
        write_json(args.output / 'timing_summary.json', timing)
        return
    arrays, screens, endpoint = exposure_arrays(args.source, args.output)
    heat = exposure_analysis(arrays, screens, args.source, args.output)
    write_json(args.output / 'summary.json', dict(complete=True, timing=timing, heat=heat,
        interpretation='Conditional finite-ensemble disagreement, not a probabilistic uncertainty distribution',
        fixed_inputs=['Median recorded sowing date', '1981–2010 reference climate', 'Fitted parameters']))
    write_json(args.output / 'variables.json', dict(
        timing_units='days; future minus historical; negative indicates advancement or shortening',
        exposure_units='fractional days with daily Tmax at or above threshold',
        exposure_change='Future period minus historical period; historical and future years are not paired',
        screen_units='days after sowing; endpoint day excluded from before-screen status',
        screen_start='max(sowing date, July1); excludes presowing and spring freezing',
        missing='NaN; never replaced by zero or extrapolated dates',
        factorial_units='Sums of squares in squared days; shares are fractions of total finite-ensemble SS',
        factorial_model_dependence='RF and MLP share beta thermal parameters; group-mean sensitivity is descriptive',
        heat_array_axes=['gcm', 'period', 'year_index', 'weather_cell', 'phenology_model', 'threshold'],
        stage_boundaries=['Flowering-proxy category R1', 'Milk category R3'],
        seed='No stochastic resampling in finite-ensemble climate summaries'))
    inputs = dict(timing['source_sha256'])
    inputs[str(ROOT / 'data/other/weather_manifest.json')] = sha(ROOT / 'data/other/weather_manifest.json')
    outputs = {str(p.relative_to(args.output)): sha(p) for p in args.output.rglob('*')
               if p.is_file() and p.name != 'verification.json'}
    write_json(args.output / 'verification.json', dict(complete=True,
        source_sha256=inputs, code_sha256={str(Path(__file__)): sha(__file__)},
        output_sha256=outputs, annual_prediction_sources='annual_sources.json',
        checks=['All 300 annual prediction checksums and site/stage ordering verified',
                'Daily forcing read through verified consolidated weather stores',
                'All factorial SS components sum to total SS',
                'No missing arrival imputed or assigned zero exposure',
                'Separate complete-five, complete-four and own-model supports retained']))
    print(json.dumps(dict(timing=timing, heat=heat), indent=2), flush=True)


if __name__ == '__main__':
    main()
