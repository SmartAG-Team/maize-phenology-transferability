"""Audit shared thermal baselines and cancellation in SSP change estimates."""

from data_paths import release_directory, resolve_legacy_path

from simulation.provenance import verify_recorded_hash

from pathlib import Path

import json

import pickle

import numpy as np

import pandas as pd

from .data import BASE, sha

from .ssp_climate import OUT

from model.thermal import beta_rate, ocm_rate

def build(base=BASE, out=OUT):
    base, out = release_directory(base), resolve_legacy_path(out)
    destination = out / 'model_dependence'
    destination.mkdir(exist_ok=True)
    source = json.loads((out / 'results_verification.json').read_text())
    inputs = {out / name: source['results_sha256'][name] for name in
              ['period_schedules.npz', 'response_arrays.npz', 'complete_sites.csv', 'ensemble_responses.csv']}
    for path, digest in inputs.items():
        if not verify_recorded_hash(path, digest):
            raise ValueError('SSP source changed: ' + str(path))
    with np.load(out / 'period_schedules.npz') as archive:
        x = archive['schedules'].astype(np.float64)
        families, gcms, periods = [archive[k].tolist() for k in ['families', 'gcms', 'periods']]
    with np.load(out / 'response_arrays.npz') as archive:
        eligible, response = archive['eligible'], archive['responses']
    sites = pd.read_csv(out / 'complete_sites.csv')
    means = x[:, :, :, eligible].mean(axis=2)
    del x
    beta = families.index('nonlinear_T')
    levels, contrasts, exact_differences = [], [], []
    metrics = ['R6_date_change', 'VT_R6_duration_change']
    for mi, gcm in enumerate(gcms):
        for pi, period in enumerate(periods):
            for fi, family in enumerate(families):
                for ei, endpoint in enumerate(['VT', 'R6']):
                    levels.append(dict(gcm=gcm, period=period, family=family, endpoint=endpoint,
                                       mean_days_after_sowing=float(means[mi, pi, :, fi, ei].mean()),
                                       sites=len(sites), unit='d'))
        for si, scenario in enumerate(periods[1:]):
            for fi, family in enumerate(families):
                historical = means[mi, 0, :, fi] - means[mi, 0, :, beta]
                future = means[mi, si + 1, :, fi] - means[mi, si + 1, :, beta]
                differences = future - historical
                for ei, metric in enumerate(metrics):
                    values = differences[:, 1] if ei == 0 else differences[:, 1] - differences[:, 0]
                    independent = response[mi, si, :, fi, ei] - response[mi, si, :, beta, ei]
                    exact_differences.append(float(np.max(np.abs(values - independent))))
                    if not np.allclose(values, independent, atol=1e-10, rtol=0):
                        raise ValueError('Arrival-offset cancellation does not reproduce change contrast')
                    for zone in ['all', *sorted(sites.en_zone.unique())]:
                        mask = np.ones(len(sites), bool) if zone == 'all' else sites.en_zone.eq(zone).to_numpy()
                        v = values[mask]
                        contrasts.append(dict(gcm=gcm, scenario=scenario, family=family,
                            reference='nonlinear_T', metric=metric, en_zone=zone, sites=len(v),
                            mean_change_contrast_d=float(v.mean()), mean_absolute_change_contrast_d=float(np.abs(v).mean()),
                            percentile_05_d=float(np.quantile(v, .05)), median_d=float(np.median(v)),
                            percentile_95_d=float(np.quantile(v, .95))))
    baselines = []
    for folder in sorted((base / 'fits').glob('spatial_*')):
        path = folder / 'bundle.pkl'; inputs[path] = sha(path)
        with path.open('rb') as stream:
            models = pickle.load(stream)['models']
        reference = models['nonlinear_T']
        for family in ['residual_RF', 'residual_MLP']:
            linked = models[family]['base']
            identical = (np.array_equal(reference['thresholds'], linked['thresholds'])
                         and linked['curvature'] == reference['curvature']
                         and linked['response'] == reference['response'])
            if not identical:
                raise ValueError('Residual model does not share the final beta baseline')
            baselines.append(dict(case=folder.name, family=family, shared_beta_baseline=identical,
                                  curvature=reference['curvature'], stage_thresholds=len(reference['thresholds'])))
    if len(baselines) != 10:
        raise ValueError('Five spatial folds required')
    pd.DataFrame(levels).to_csv(destination / 'period_arrival_means.csv', index=False)
    pd.DataFrame(contrasts).to_csv(destination / 'change_contrasts.csv', index=False)
    pd.DataFrame(baselines).to_csv(destination / 'shared_baselines.csv', index=False)
    temperatures = np.array([12, 15, 20, 25, 28, 30, 32], float)
    pd.DataFrame(dict(temperature_C=temperatures, linear_rate=ocm_rate(temperatures),
        linear_increment_2C=ocm_rate(temperatures + 2) - ocm_rate(temperatures),
        beta_rate_k025=beta_rate(temperatures, .25),
        beta_increment_2C_k025=beta_rate(temperatures + 2, .25) - beta_rate(temperatures, .25),
        rate_unit='equivalent_degree_days_per_day')).to_csv(destination / 'temperature_response.csv', index=False)
    inputs[Path(__file__)] = sha(__file__)
    for name in ['model/prediction.py', 'model/thermal.py', 'model/common/features.py']:
        path = Path(__file__).resolve().parents[3] / name
        inputs[path] = sha(path)
    proof = dict(complete=True, sites=len(sites), spatial_folds=5,
        maximum_change_identity_error_d=max(exact_differences),
        source_files={str(path): digest for path, digest in inputs.items()},
        output_sha256={p.name: sha(p) for p in destination.glob('*.csv')},
        contrast='Future-minus-historical change in effective model-minus-beta arrival offsets',
        percentiles='Descriptive distribution across retained locations, not confidence limits')
    (destination / 'verification.json').write_text(json.dumps(proof, indent=2) + '\n')
    return proof

def evidence(out=OUT):
    destination = resolve_legacy_path(out) / 'model_dependence'
    proof = json.loads((destination / 'verification.json').read_text())
    if not proof['complete'] or proof['maximum_change_identity_error_d'] > 1e-10:
        raise ValueError('Incomplete SSP model-dependence audit')
    for path, digest in proof['source_files'].items():
        if not verify_recorded_hash(path, digest):
            raise ValueError('Model-dependence input changed: ' + path)
    for name, digest in proof['output_sha256'].items():
        if not verify_recorded_hash(destination / name, digest):
            raise ValueError('Model-dependence output changed: ' + name)
    return dict(complete=True, sites=proof['sites'], spatial_folds=5,
                verification_sha256=sha(destination / 'verification.json'))

if __name__ == '__main__':
    print(json.dumps(build(), indent=2))
