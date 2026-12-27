"""Matched R1/R3 boundary timing on the exact frozen exposure-unit cohorts.

Per-unit MAE averages the two absolute boundary errors; signed bias averages
the two simulated-minus-observed boundary errors. This audit links boundary
accuracy and weather-exposure accuracy on identical units without refitting.
"""

from data_paths import release_directory

from simulation.provenance import verify_recorded_hash

from pathlib import Path

import argparse

import hashlib

import json

import numpy as np

import pandas as pd

from . import VERSION

from .data import BASE, sha

from .day_metrics import clustered_estimates, SEED

from simulation.calibration import FAMILIES

PROTOCOLS = ('spatial', 'temporal_2011', 'temporal_2016')

def _common_cohort(frame):
    if frame.duplicated(['protocol', 'u']).any() or frame.duplicated(['protocol', 'unit']).any():
        raise ValueError('Repeated protocol/unit identity in exposure predictions')
    if frame.common_finite.isna().any() or not frame.common_finite.isin([True, False]).all():
        raise ValueError('common_finite must contain explicit Boolean flags')
    if not frame.source.eq('DWD').all() or not frame.country.eq('DE').all():
        raise ValueError('Matched exposure cohort must retain DWD Germany provenance')
    common = frame.loc[frame.common_finite].copy()
    boundaries = ['observed_start', 'observed_end',
        *[family + suffix for family in FAMILIES for suffix in ['_start', '_end']]]
    if not np.isfinite(common[boundaries].to_numpy(float)).all():
        raise ValueError('Declared common cohort has nonfinite boundaries')
    for family in ['observed', *FAMILIES]:
        if not common[family + '_end'].gt(common[family + '_start']).all():
            raise ValueError('Declared common cohort has nonpositive ' + family + ' interval')
    return common

def boundary_scores(frame, replicates=2000):
    """One unit per row; identical cell draws for six scores and paired changes."""
    if not isinstance(replicates, int) or replicates < 0:
        raise ValueError('Bootstrap replicates must be a nonnegative integer')
    common = _common_cohort(frame)
    rows = []
    for protocol, group in common.groupby('protocol', sort=True):
        start = group[[family + '_start' for family in FAMILIES]].to_numpy(float)
        end = group[[family + '_end' for family in FAMILIES]].to_numpy(float)
        ds = start - group.observed_start.to_numpy(float)[:, None]
        de = end - group.observed_end.to_numpy(float)[:, None]
        mae, bias = .5 * (abs(ds) + abs(de)), .5 * (ds + de)
        beta, mlp = FAMILIES.index('nonlinear_T'), FAMILIES.index('residual_MLP')
        values = np.c_[mae, bias, mae[:, mlp] - mae[:, beta], bias[:, mlp] - bias[:, beta]]
        estimates = clustered_estimates(group, values, replicates=replicates, seed=SEED)
        for i, metric in enumerate(['boundary_mae_days', 'boundary_bias_days']):
            for j, family in enumerate(FAMILIES):
                rows.append(dict(protocol=protocol, family=family, metric=metric,
                    source='DWD', country='DE', unit='days',
                    **estimates[i * len(FAMILIES) + j]))
        for j, metric in enumerate(['paired_boundary_mae_days', 'paired_boundary_bias_days']):
            rows.append(dict(protocol=protocol, family='mlp_minus_beta', metric=metric,
                source='DWD', country='DE', unit='days',
                **estimates[2 * len(FAMILIES) + j]))
    return pd.DataFrame(rows)

def run(base=BASE, replicates=2000):
    """Add the boundary score CSV and checksum-bound summary; preserve sources."""
    base = release_directory(base)
    folder = base / 'analysis'
    path = folder / 'exposure_predictions.csv.gz'
    source_digest = sha(path)
    frame = pd.read_csv(path, low_memory=False)
    if set(frame.protocol) != set(PROTOCOLS):
        raise ValueError('Exposure boundary audit requires the three exposure protocols')
    common = _common_cohort(frame)
    scores = boundary_scores(frame, replicates)
    inputs = {str(path): source_digest, str(Path(__file__)): sha(__file__)}
    from . import day_metrics
    inputs[str(Path(day_metrics.__file__))] = sha(day_metrics.__file__)
    exposure_receipt = folder / 'exposure_summary.json'
    if exposure_receipt.exists():
        receipt = json.loads(exposure_receipt.read_text())
        if receipt['output_sha256']['exposure_predictions.csv.gz'] != source_digest:
            raise ValueError('Frozen exposure prediction checksum differs from its receipt')
        expected = {row['protocol']: int(row['common_units']) for row in receipt['cohort']}
        actual = common.groupby('protocol').size().to_dict()
        if actual != expected:
            raise ValueError('Matched boundary/exposure cohort counts differ')
        inputs[str(exposure_receipt)] = sha(exposure_receipt)
    cohorts = []
    for protocol, group in common.groupby('protocol', sort=True):
        ordered = group.sort_values('u')
        identities = [dict(u=int(row.u), unit=str(row.unit), weather_cell=str(row.weather_cell),
            case=str(row.case)) for row in ordered.itertuples()]
        identity_bytes = json.dumps(identities, sort_keys=True, separators=(',', ':')).encode()
        all_count = int(frame.protocol.eq(protocol).sum())
        cohorts.append(dict(protocol=protocol, observations=len(group), weather_cells=group.weather_cell.nunique(),
            input_eligible_units=all_count, noncommon_excluded_units=all_count - len(group),
            unit_ids=[int(value) for value in ordered.u], unit_names=ordered.unit.astype(str).tolist(),
            cohort_identity_sha256=hashlib.sha256(identity_bytes).hexdigest()))
    destination = folder / 'exposure_boundary_scores.csv'
    scores.to_csv(destination, index=False)
    if not verify_recorded_hash(path, source_digest):
        raise ValueError('Exposure source predictions changed during matched audit')
    summary = dict(complete=True, version=VERSION, scores=len(scores), protocols=list(PROTOCOLS),
        input_sha256=inputs, output_sha256={destination.name: sha(destination)}, cohorts=cohorts,
        common_support='Exactly exposure_predictions.common_finite rows; one record per protocol/unit, with no extra finite-model filtering',
        per_unit_mae='.5 * (abs(simulated_start - observed_start) + abs(simulated_end - observed_end))',
        per_unit_bias='.5 * ((simulated_start - observed_start) + (simulated_end - observed_end))',
        pairing='MLP minus Beta thermal within each unit before averaging and cluster resampling',
        weighting='Equal units; the two boundaries each receive half of their unit weight',
        bootstrap=dict(replicates=replicates, seed=SEED, confidence_level=.95,
            unit='Whole weather-grid cell; all within-cell years, units and models retained together',
            shared_draws='All five model MAE/bias estimates and both paired contrasts use identical draws per protocol',
            conditioning='Fixed fitted models, folds, observed DWD boundary pairs and exposure eligibility'),
        paired_scores=scores[scores.family.eq('mlp_minus_beta')].to_dict('records'),
        interpretation='Boundary timing and threshold-exposure accuracy are evaluated on identical DWD German units. '
            'The flowering boundary is the DWD BBCH61 male-flowering proxy for Iowa R1; R3 denotes BBCH75 milk. '
            'Boundary timing improvement alone does not demonstrate improved threshold-exposure accuracy, crop injury or yield outcomes.',
        model_training_performed=False, source_predictions_modified=False)
    (folder / 'exposure_boundary_summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n')
    return summary

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=BASE)
    parser.add_argument('--replicates', type=int, default=2000)
    args = parser.parse_args()
    summary = run(args.output, args.replicates)
    print(json.dumps(dict(complete=summary['complete'], scores=summary['scores'],
        cohorts=[{key: row[key] for key in ['protocol', 'observations', 'weather_cells']}
                 for row in summary['cohorts']], paired_scores=summary['paired_scores'])))
