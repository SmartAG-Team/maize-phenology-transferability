"""SSP sensitivity to expanded beta-curvature selection and fitting budget."""
from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd

from model.beta_thermal.model import load_parameters
from simulation.common.climate import _inputs
from .climate import (ROOT, SOURCE, OUT, GCMS, PERIODS, HISTORICAL, FUTURE, SCENARIOS,
    STAGES, THRESHOLDS, sha, write_json, beta_variant_schedules, fractional_heat,
    complete_support, period_changes, _zone_masks, _write_csv)

VARIANTS = ('beta_expanded_320', 'beta_expanded_1280')
PARAMETERS = ROOT / 'data/simulation_results/earths_future_revision_20261101/calibration/selected_beta_parameters.json'


def cache_identity(dependencies, gcm, period, year):
    """Bind an annual calculation to every upstream byte identity and job rule."""
    import sys
    import torch
    return dict(schema='expanded_beta_annual_cache_v2',
        job=dict(gcm=gcm, period=period, year=int(year), variants=list(VARIANTS),
                 heat_threshold_c=list(THRESHOLDS), horizon_d=367),
        runtime=dict(python=sys.version, numpy=np.__version__, pandas=pd.__version__, torch=torch.__version__),
        dependencies={name: dict(path=str(Path(path).resolve()), sha256=sha(path))
                      for name, path in sorted(dependencies.items())})


def cache_reusable(target, receipt, identity):
    """Old parameter-only receipts are insufficient for reusing computed arrays."""
    return (Path(target).is_file() and receipt.get('complete') is True
            and receipt.get('cache_identity') == identity and receipt.get('sha256') == sha(target))


def dependency_files(parameters=PARAMETERS, source=SOURCE):
    """Inputs and numerical implementations used by the annual thermal replay."""
    paths = {'selected_parameters': Path(parameters), 'sites_and_fold_assignment': Path(source) / 'sites.csv',
        'original_beta_parameters': ROOT / 'model/beta_thermal/parameters.json',
        'weather_manifest': ROOT / 'data/other/weather_manifest.json'}
    for relative in ('code/research/earths_future_revision/climate_beta.py',
                     'code/research/earths_future_revision/climate.py',
                     'model/beta_thermal/model.py', 'model/common/thermal_parameters.py',
                     'model/common/schedules.py', 'model/common/thermal.py',
                     'model/common/schema.py',
                     'model/common/reference.py', 'model/common/reference_parameters.json',
                     'simulation/common/climate.py', 'simulation/common/climate_inputs.py',
                     'simulation/common/weather_store.py', 'code/observations/daylength.py',
                     'data_paths.py'):
        paths['implementation:' + relative] = ROOT / relative
    return paths


def run(parameters=PARAMETERS, source=SOURCE, out=OUT / 'expanded_beta'):
    from simulation.common.weather_store import store_path, verify_store
    parameters, source, out = map(Path, (parameters, source, out))
    out.mkdir(parents=True, exist_ok=True)
    annual = out / 'annual'
    annual.mkdir(exist_ok=True)
    sites = pd.read_csv(source / 'sites.csv')
    original = {case: load_parameters(case) for case in sites.case.unique()}
    p = json.loads(parameters.read_text())
    selected = {variant: {case: dict(p[case][variant], thresholds=np.asarray(p[case][variant]['thresholds'], np.float32))
                         for case in sites.case.unique()} for variant in VARIANTS}
    digest = sha(parameters)
    dependencies = dependency_files(parameters, source)
    # The manifest is part of the cache contract, and each physical weather store
    # is independently verified before any cached calculation can be reused.
    for kind in ('baseline', 'ssp'):
        verify_store(store_path(kind))
    all_sources = {str(path): sha(path) for path in dependencies.values()}
    timing = np.full((5, 3, 20, len(sites), 2, 2), np.nan, np.float32)
    heat = np.full((5, 3, 20, len(sites), 2, 3), np.nan, np.float32)
    replay_error = 0.
    for gi, gcm in enumerate(GCMS):
        for pi, period in enumerate(PERIODS):
            for yi, year in enumerate(HISTORICAL if pi == 0 else FUTURE):
                stem = f'{gcm}_{period}_{year}'
                target, receipt = annual / (stem + '.npz'), annual / (stem + '.json')
                path = source / 'predictions' / (stem + '.npz')
                source_receipt = path.with_suffix('.json')
                expected = json.loads(source_receipt.read_text())
                original_hash = sha(path)
                if not expected['complete'] or expected['sha256'] != original_hash:
                    raise ValueError('Changed source phenology prediction: ' + str(path))
                identity = cache_identity(dict(dependencies, original_prediction=path,
                    original_prediction_receipt=source_receipt), gcm, period, year)
                all_sources[str(path)], all_sources[str(source_receipt)] = original_hash, sha(source_receipt)
                if target.exists() and receipt.exists():
                    info = json.loads(receipt.read_text())
                    reuse = cache_reusable(target, info, identity)
                else:
                    reuse = False
                if reuse:
                    with np.load(target) as a:
                        if (not np.array_equal(a['weather_cell'], sites.weather_cell.to_numpy(str))
                                or not np.array_equal(a['variants'], np.asarray(VARIANTS))):
                            raise ValueError('Cached expanded-beta site/fold or variant identity differs')
                        t, h = a['timing'], a['heat_d']
                    maximum = info['original_beta_max_replay_error_d']
                else:
                    raw, _, valid, hashes = _inputs(gcm, period, year, sites, ROOT / 'data/weather')
                    if not valid.all():
                        raise ValueError('Incomplete local climate inputs')
                    control = beta_variant_schedules(raw, sites, original)
                    with np.load(path) as a:
                        reference = a['nonlinear_T']
                    if not np.array_equal(np.isfinite(control), np.isfinite(reference)):
                        raise ValueError('Original-beta replay availability differs')
                    maximum = float(np.max(np.abs(control[np.isfinite(control)] - reference[np.isfinite(reference)])))
                    if maximum > .001:
                        raise ValueError('Original-beta replay differs by more than .001d')
                    forecasts = [beta_variant_schedules(raw, sites, selected[v]) for v in VARIANTS]
                    t = np.stack([z[:, [STAGES.index('VT'), STAGES.index('R6')]] for z in forecasts], axis=1).astype(np.float32)
                    h = np.stack([fractional_heat(raw[:, :, 1], z[:, STAGES.index('R1')],
                                                  z[:, STAGES.index('R3')]) for z in forecasts], axis=1).astype(np.float32)
                    np.savez_compressed(target, timing=t, heat_d=h, weather_cell=sites.weather_cell.to_numpy(str),
                                        variants=VARIANTS, heat_threshold_c=THRESHOLDS)
                    write_json(receipt, dict(complete=True, parameters_sha256=digest, sha256=sha(target),
                        cache_identity=identity, original_prediction_sha256=original_hash, climate_source_sha256=hashes,
                        original_beta_max_replay_error_d=maximum))
                timing[gi, pi, yi], heat[gi, pi, yi] = t, h
                replay_error = max(replay_error, maximum)
            print('Expanded-beta projections:', gcm, period, flush=True)
    timing_support = complete_support(timing).all(axis=1)
    heat_support = np.isfinite(heat).all(axis=(0, 1, 2, 4, 5))
    changes = period_changes(timing)
    with np.load(OUT / 'timing_response_arrays.npz') as a:
        original_changes = a['response'][..., 1, :]
        five_timing, four_timing = a['complete_all'], a['complete_without_linear']
        beta_timing = a['complete_by_model'][:, 1]
    with np.load(OUT / 'heat_exposure_arrays.npz') as a:
        original_heat = a['exposure_d'][..., 1, :]
    heat_masks = pd.read_csv(OUT / 'heat_site_support.csv')
    five_heat = heat_masks.heat_complete_all_five.to_numpy(bool)
    four_heat = heat_masks.heat_complete_four.to_numpy(bool)
    beta_heat = heat_masks.heat_complete_nonlinear_T.to_numpy(bool)
    cohorts = dict(original_all_five=five_timing & timing_support,
                   competitive_four=four_timing & timing_support,
                   beta_and_expanded=beta_timing & timing_support)
    heat_cohorts = dict(original_all_five=five_heat & heat_support,
                        competitive_four=four_heat & heat_support,
                        beta_and_expanded=beta_heat & heat_support)
    site_table = sites.copy()
    site_table['expanded_beta_timing_complete'] = timing_support
    site_table['expanded_beta_heat_complete'] = heat_support
    _write_csv(out / 'site_support.csv', site_table)
    rows, heat_rows = [], []
    names = ('beta_original', *VARIANTS)
    combined_changes = np.concatenate([original_changes[..., None, :], changes], axis=3)
    combined_heat = np.concatenate([original_heat[..., None, :], heat], axis=4)
    heat_means = combined_heat.astype(float).mean(axis=2)
    for si, scenario in enumerate(SCENARIOS):
        for cohort, mask in cohorts.items():
            for zone, zonal in _zone_masks(sites):
                use = mask & zonal
                if not use.any():
                    continue
                for vi, name in enumerate(names):
                    for ei, metric in enumerate(('R6_date_change', 'VT_R6_duration_change')):
                        values = combined_changes[:, si, use, vi, ei].mean(axis=1)
                        if not np.isfinite(values).all():
                            raise ValueError('Expanded-beta timing cohort not finite')
                        rows.append(dict(scenario=scenario, cohort=cohort, en_zone=zone, variant=name,
                            metric=metric, sites=int(use.sum()), mean_change_d=float(values.mean()),
                            gcm_min_d=float(values.min()), gcm_max_d=float(values.max())))
        for cohort, mask in heat_cohorts.items():
            for zone, zonal in _zone_masks(sites):
                use = mask & zonal
                if not use.any():
                    continue
                for vi, name in enumerate(names):
                    for ti, threshold in enumerate(THRESHOLDS):
                        historical = heat_means[:, 0, use, vi, ti].mean(axis=1)
                        future = heat_means[:, si + 1, use, vi, ti].mean(axis=1)
                        values = future - historical
                        if not np.isfinite(values).all():
                            raise ValueError('Expanded-beta exposure cohort not finite')
                        heat_rows.append(dict(scenario=scenario, cohort=cohort, en_zone=zone, variant=name,
                            threshold_c=threshold, sites=int(use.sum()), baseline_exposure_d=float(historical.mean()),
                            future_exposure_d=float(future.mean()), change_d=float(values.mean()),
                            gcm_min_d=float(values.min()), gcm_max_d=float(values.max())))
    _write_csv(out / 'timing_responses.csv', pd.DataFrame(rows))
    _write_csv(out / 'heat_responses.csv', pd.DataFrame(heat_rows))
    np.savez_compressed(out / 'period_arrays.npz', timing=timing, exposure_d=heat,
        timing_complete=timing_support, heat_complete=heat_support,
        weather_cell=sites.weather_cell.to_numpy(str), variants=VARIANTS, periods=PERIODS, gcms=GCMS)
    summary = dict(complete=True, variants=list(VARIANTS), all_sites=len(sites),
        complete_timing=int(timing_support.sum()), complete_heat=int(heat_support.sum()),
        max_original_beta_replay_error_d=replay_error,
        curves={case: {v: p[case][v]['curvature'] for v in VARIANTS} for case in p},
        interpretation='Source-selected response and optimization-budget sensitivity; not an improved independent model or physiological calibration')
    write_json(out / 'summary.json', summary)
    write_json(out / 'verification.json', dict(complete=True,
        source_sha256=all_sources, code_sha256={str(Path(__file__)): sha(__file__),
        str(ROOT / 'code/research/earths_future_revision/climate.py'): sha(ROOT / 'code/research/earths_future_revision/climate.py')},
        output_sha256={str(q.relative_to(out)): sha(q) for q in out.rglob('*') if q.is_file() and q.name != 'verification.json'}))
    print(json.dumps(summary, indent=2), flush=True)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parameters', type=Path, default=PARAMETERS)
    parser.add_argument('--output', type=Path, default=OUT / 'expanded_beta')
    args = parser.parse_args()
    run(parameters=args.parameters, out=args.output)
