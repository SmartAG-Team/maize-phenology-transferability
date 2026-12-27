"""Descriptive response diagnostics from frozen spatial-test predictions; no fitting."""

from data_paths import release_directory, resolve_legacy_path

from data_paths import dataset_file

from simulation.provenance import verify_recorded_hash

from pathlib import Path

import json

import pickle

import numpy as np

import pandas as pd

from .data import BASE, ROOT, sha

from model.thermal import ocm_rate, beta_rate

OUT = ROOT / 'data/simulation_results/iowa_beta_diagnostics_20261031'

def build(base=BASE, out=OUT):
    base, out = release_directory(base), resolve_legacy_path(out)
    out.mkdir(parents=True, exist_ok=True)
    temperatures = np.array([10., 12., 15., 20., 25., 30., 35.])
    response = pd.DataFrame(dict(temperature_c=temperatures,
        linear_rate=ocm_rate(temperatures), beta_k1_rate=beta_rate(temperatures, 1),
        beta_k025_rate=beta_rate(temperatures, .25)))
    response['linear_relative_to25'] = response.linear_rate / float(ocm_rate(25))
    response['beta_relative_to25'] = response.beta_k025_rate / float(beta_rate(25, .25))
    response.to_csv(out / 'response_comparison.csv', index=False)

    paths = [base / 'analysis/day_stages.csv', base / 'analysis/day_overall.csv',
        base / 'analysis/day_predictions.csv.gz', (dataset_file(base, 'units.csv.gz')),
        Path(__file__), ROOT / 'model/thermal.py']
    stages = pd.read_csv(paths[0])
    q = stages[stages.protocol.eq('spatial') & stages.family.isin(['T', 'nonlinear_T'])
        & stages.metric.eq('mae_days')]
    stage = q.pivot(index=['stage', 'observations'], columns='family', values='value').reset_index()
    stage['absolute_error_reduction_d'] = stage.observations * (stage['T'] - stage.nonlinear_T)
    stage.to_csv(out / 'stage_contributions.csv', index=False)
    raw = pd.read_csv(paths[2], usecols=['label_id', 'u', 'protocol', 'stage', 'common_finite',
        'T_error_days', 'nonlinear_T_error_days'])
    raw = raw[raw.protocol.eq('spatial') & raw.common_finite].copy()
    if not raw.label_id.is_unique or len(raw) != stage.observations.sum():
        raise ValueError('Spatial records must be unique and match the stage summaries')
    reduction = (raw.T_error_days.abs() - raw.nonlinear_T_error_days.abs()).sum()
    if not np.isclose(stage.absolute_error_reduction_d.sum(), reduction, atol=1e-6, rtol=0):
        raise ValueError('Stage contributions do not reconstruct the paired error reduction')
    overall = pd.read_csv(paths[1])
    overall = overall[overall.protocol.eq('spatial') & overall.metric.eq('mae_days')].set_index('family')
    if not np.isclose(reduction / len(raw), overall.loc['T', 'value'] - overall.loc['nonlinear_T', 'value'],
            atol=1e-10, rtol=0):
        raise ValueError('Paired error reduction differs from the published overall comparison')

    units = pd.read_csv(paths[3], usecols=['u', 'mat_c'])
    r6 = raw[raw.stage.eq('R6')].merge(units, on='u', validate='many_to_one')
    if len(r6) != raw.stage.eq('R6').sum() or r6.mat_c.isna().any():
        raise ValueError('Reference-climate join must preserve all R6 records')
    labels = ['coolest', 'second', 'third', 'warmest']
    r6['climate_quartile'], cutpoints = pd.qcut(r6.mat_c, 4, labels=labels, retbins=True)
    summary = r6.groupby('climate_quartile', observed=True).agg(observations=('u', 'size'),
        reference_mat_c=('mat_c', 'mean'), linear_bias_d=('T_error_days', 'mean'),
        beta_bias_d=('nonlinear_T_error_days', 'mean'),
        linear_mae_d=('T_error_days', lambda x: x.abs().mean()),
        beta_mae_d=('nonlinear_T_error_days', lambda x: x.abs().mean())).reset_index()
    summary['mat_lower_c'] = cutpoints[:-1]
    summary['mat_upper_c'] = cutpoints[1:]
    summary.to_csv(out / 'r6_climate_quartiles.csv', index=False)
    r6.to_csv(out / 'r6_records.csv.gz', index=False, compression={'method': 'gzip', 'mtime': 0})

    trials, fitted = [], []
    for path in sorted((base / 'fits').glob('spatial*/fit_receipt.json')):
        paths.extend([path, path.parent / 'bundle.pkl'])
        selected = json.loads(path.read_text())['fitting']['selected']
        for candidate in selected['nonlinear_T']['candidates']:
            trials.append(dict(case=path.parent.name, **{key: candidate[key] for key in
                ['curvature', 'selected_steps', 'date_mae', 'visit_nll', 'invalid_fraction',
                    'combined_selection_loss']}))
        with (path.parent / 'bundle.pkl').open('rb') as stream:
            bundle = pickle.load(stream)
        for family in ['T', 'nonlinear_T']:
            model = bundle['models'][family]
            fitted.append(dict(case=path.parent.name, family=family, curvature=model['curvature'],
                updates=model['calibration_updates'], R6_threshold=model['thresholds'][16]))
    fitted = pd.DataFrame(fitted)
    if len(fitted) != 10 or fitted.case.nunique() != 5:
        raise ValueError('Five frozen spatial folds are required')
    pd.DataFrame(trials).to_csv(out / 'internal_curvature_candidates.csv', index=False)
    fitted.to_csv(out / 'fitted_parameters.csv', index=False)
    metadata = dict(temperature_c='Daily temperature, °C',
        rates='Equivalent thermal accumulation, °C d per day; fixed peak 22, cardinal temperatures 8, 30, 44 °C',
        relative_progress='Daily accumulation divided by accumulation at 25 °C, dimensionless',
        reference_mat_c='1981–2010 reference mean annual temperature, °C; not growing-season temperature',
        climate_quartiles='Equal-record R6 quartiles; right-closed with the minimum included; ties retained together',
        errors='d; simulated minus observed time under each record\'s original observation operator',
        r6_records='One common-finite spatial-test R6 observation per label_id; both sources retained',
        stage_contributions='Sum of paired absolute-error reductions, d; can be negative',
        internal_candidates='Calibration selection only; not an independent outer-test ablation',
        inference='Descriptive strata without causal attribution or uncertainty intervals; source and geography can differ')
    (out / 'variables.json').write_text(json.dumps(metadata, indent=2) + '\n')
    share = stage.loc[stage.stage.isin(['R3', 'R4', 'R6']), 'absolute_error_reduction_d'].sum() / reduction
    proof = dict(complete=True, spatial_records=len(raw), R6_records=len(r6),
        reproductive_stage_share_of_MAE_reduction=float(share), reference_mat_quartile_cutpoints_c=cutpoints.tolist(),
        relative_progress_at15_c=dict(linear=float(ocm_rate(15) / ocm_rate(25)),
            beta_k025=float(beta_rate(15, .25) / beta_rate(25, .25))),
        all_spatial_beta_curvatures_equal025=bool(fitted.loc[fitted.family.eq('nonlinear_T'), 'curvature'].eq(.25).all()),
        source_sha256={str(p): sha(p) for p in paths},
        output_sha256={p.name: sha(p) for p in sorted(out.iterdir())
            if p.is_file() and p.name != 'verification.json'}, model_training_performed=False,
        interpretation='Selected curvature and refitted thresholds jointly change predictions. The lowest curvature candidate is a search boundary, not an identified interior optimum. Reference-climate strata preserve the mixed observation operators and unresolved source-calendar uncertainty.')
    (out / 'verification.json').write_text(json.dumps(proof, indent=2) + '\n')
    return proof

def evidence(out=OUT):
    out = resolve_legacy_path(out)
    proof = json.loads((out / 'verification.json').read_text())
    if not proof['complete']:
        raise ValueError('Incomplete thermal-response diagnostics')
    for path, digest in proof['source_sha256'].items():
        if not verify_recorded_hash(path, digest):
            raise ValueError('Thermal-response diagnostic input changed: ' + path)
    for name, digest in proof['output_sha256'].items():
        if not verify_recorded_hash(out / name, digest):
            raise ValueError('Thermal-response diagnostic output changed: ' + name)
    return proof

if __name__ == '__main__':
    print(json.dumps(build(), indent=2))
