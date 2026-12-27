"""Post-fit temperature diagnostics of the two-model validation results.

Temperature groups use fixed weather windows, independent of either model's
predicted stage dates. Historical/climate evidence is read without alteration.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .two_model_config import HIST, OUT, ROOT
from .verification import sha

WEATHER = OUT / 'weather_validation'
SEED = 20261115
GROUP_NAMES = ('Coolest third', 'Middle third', 'Warmest third')
ERRORS = ['T_error_days', 'linear_MLP_error_days']


def seasonal_temperature(raw, lengths, *, days=120):
    """Mean of daily (Tmin + Tmax)/2 in a fixed post-sowing window."""
    raw, lengths = np.asarray(raw), np.asarray(lengths)
    if (raw.ndim != 3 or raw.shape[2] < 2 or lengths.shape != (len(raw),)
            or not isinstance(days, int) or days <= 0 or days > raw.shape[1]
            or np.any(lengths < days)):
        raise ValueError('A complete fixed weather window is required')
    temperature = np.asarray(raw[:, :days, :2], float)
    if not np.isfinite(temperature).all() or np.any(temperature[:, :, 0] > temperature[:, :, 1]):
        raise ValueError('Finite ordered daily temperature extrema required')
    return temperature.mean(axis=(1, 2))


def temperature_groups(values, cutpoints):
    values, cutpoints = np.asarray(values, float), np.asarray(cutpoints, float)
    if (cutpoints.shape != (2,) or not np.isfinite(cutpoints).all()
            or not cutpoints[0] < cutpoints[1] or not np.isfinite(values).all()):
        raise ValueError('Two increasing finite cutoffs and finite temperatures required')
    return np.searchsorted(cutpoints, values, side='right')


def _bounds(values, alpha=.05):
    values = np.asarray(values, float)
    finite = values[np.isfinite(values)]
    return tuple(np.quantile(finite, [alpha / 2, 1 - alpha / 2])) if len(finite) else (np.nan, np.nan)


def joint_weather_scores(frame, *, equal_location, replicates=4000, seed=SEED, family_size=6):
    """Paired weather-cell draws shared across all three temperature groups."""
    q = frame.copy()
    if not len(q) or not np.isfinite(q[ERRORS].to_numpy(float)).all():
        raise ValueError('Paired finite errors required')
    if (q[['weather_cell', 'location_id', 'condition']].isna().any().any()
            or not q.condition.isin([0, 1, 2]).all()):
        raise ValueError('Complete location, cell and temperature-group identities required')
    if not isinstance(replicates, int) or replicates < 0:
        raise ValueError('A nonnegative number of bootstrap draws is required')
    q[ERRORS] = q[ERRORS].abs()
    q['nseq'] = 1
    if equal_location:
        q = q.groupby(['weather_cell', 'location_id', 'condition'], sort=True, as_index=False).agg(
            T_error_days=('T_error_days', 'mean'),
            linear_MLP_error_days=('linear_MLP_error_days', 'mean'), nseq=('nseq', 'sum'))
    cell, cells = pd.factorize(q.weather_cell, sort=True)
    condition = q.condition.to_numpy(int)
    sums = np.zeros((len(cells), 3, 2))
    counts = np.zeros((len(cells), 3))
    np.add.at(sums, (cell, condition), q[ERRORS].to_numpy(float))
    np.add.at(counts, (cell, condition), 1)
    with np.errstate(divide='ignore', invalid='ignore'):
        point = sums.sum(axis=0) / counts.sum(axis=0)[:, None]
    rng = np.random.default_rng(seed)
    draws = []
    for begin in range(0, replicates, 100):
        frequency = rng.multinomial(len(cells), np.full(len(cells), 1 / len(cells)),
                                    size=min(100, replicates - begin))
        numerator = (frequency @ sums.reshape(len(cells), 6)).reshape(-1, 3, 2)
        denominator = frequency @ counts
        with np.errstate(divide='ignore', invalid='ignore'):
            draws.append(numerator / denominator[:, :, None])
    boot = np.concatenate(draws) if draws else np.empty((0, 3, 2))
    gains = point[:, 0] - point[:, 1]
    boot_gains = boot[:, :, 0] - boot[:, :, 1]
    rows = []
    for group, b in q.groupby('condition', sort=True):
        group = int(group)
        low, high = _bounds(boot_gains[:, group])
        slo, shi = _bounds(boot_gains[:, group], .05 / family_size)
        with np.errstate(divide='ignore', invalid='ignore'):
            pct = 100 * gains[group] / point[group, 0]
            bpct = 100 * boot_gains[:, group] / boot[:, group, 0]
        plow, phigh = _bounds(bpct)
        rows.append(dict(condition=group, condition_name=GROUP_NAMES[group],
            linear_mae_d=point[group, 0], residual_mae_d=point[group, 1],
            gain_d=gains[group], gain_low=low, gain_high=high,
            gain_simultaneous_low=slo, gain_simultaneous_high=shi,
            gain_pct=pct, gain_pct_low=plow, gain_pct_high=phigh,
            sequences=int(b.u.nunique()) if 'u' in b else int(b.nseq.sum()),
            observations=int(b.nseq.sum()), locations=b.location_id.nunique(),
            weather_cells=b.weather_cell.nunique(), bootstrap_draws=replicates,
            descriptive=b.weather_cell.nunique() < 30 or b.nseq.sum() < 100))
    contrast_draws = boot_gains[:, 2] - boot_gains[:, 0]
    low, high = _bounds(contrast_draws)
    slo, shi = _bounds(contrast_draws, .05 / 2)
    contrast = dict(value=gains[2] - gains[0], low=low, high=high,
        simultaneous_low=slo, simultaneous_high=shi, bootstrap_draws=replicates,
        valid_draws=int(np.isfinite(contrast_draws).sum()))
    return pd.DataFrame(rows), contrast


def _sources():
    from data_paths import dataset_file
    from simulation.common.data import BASE
    from simulation.common.shared_data import table_paths
    from simulation.common.weather_store import store_path
    paths = [Path(__file__), HIST / 'verification.json',
             HIST / 'day_predictions.csv.gz', HIST / 'window_predictions.csv.gz',
             HIST / 'phenology_scores.csv', HIST / 'exposure_scores.csv',
             dataset_file(BASE, 'manifest.json'), dataset_file(BASE, 'native_inputs.npz'),
             store_path('historical'), *table_paths().values()]
    paths += [ROOT / name for name in ('simulation/common/data.py',
        'simulation/common/shared_data.py', 'simulation/common/weather_store.py',
        'code/research/earths_future_revision/two_model_config.py')]
    return sorted({Path(p) for p in paths if Path(p).is_file()})


def prepare(*, replicates=4000, force=False):
    """Compute diagnostics from saved predictions or verify a matching cache."""
    sources = _sources()
    before = {str(p.relative_to(ROOT)): sha(p) for p in sources}
    proof_path = WEATHER / 'verification.json'
    if proof_path.is_file() and not force:
        proof = json.loads(proof_path.read_text())
        if (proof.get('complete') and proof.get('source_sha256') == before
                and proof.get('bootstrap_draws') == replicates
                and all((WEATHER / p).is_file() and sha(WEATHER / p) == digest
                        for p, digest in proof['output_sha256'].items())):
            return {name: pd.read_csv(WEATHER / filename)
                    for name, filename in proof['tables'].items()}
    historical = json.loads((HIST / 'verification.json').read_text())
    for filename in ('day_predictions.csv.gz', 'window_predictions.csv.gz'):
        expected = historical['output_sha256'].get(filename)
        if expected != sha(HIST / filename):
            raise ValueError('Unverified held-out predictions: ' + filename)
    from simulation.common.data import load_dataset
    data = load_dataset()
    days = pd.read_csv(HIST / 'day_predictions.csv.gz', low_memory=False)
    days = days[days.common_two].copy()
    windows = pd.read_csv(HIST / 'window_predictions.csv.gz', low_memory=False)
    windows = windows[windows.threshold_c.eq(30)].copy()
    windows = windows.rename(columns={f'{f}_exposure_error_days': f'{f}_error_days'
                                     for f in ('T', 'linear_MLP')})
    # Independently reconcile the original published point estimates.
    for outcome, source, equal_location in (('phenology', days, False), ('exposure', windows, True)):
        published = pd.read_csv(HIST / (outcome + '_scores.csv'))
        for protocol in ('spatial', 'temporal_2011'):
            b = source[source.protocol.eq(protocol)].copy()
            errors = b[ERRORS].abs()
            if equal_location:
                errors = errors.groupby(b.location_id).mean()
            point = errors.mean().to_numpy()
            ref = published[published.protocol.eq(protocol) & published.metric.eq('mae_days')]
            if 'threshold_c' in ref:
                ref = ref[ref.threshold_c.eq(30)]
            if 'outcome' in ref:
                ref = ref[ref.outcome.eq('exposure')]
            ref = ref.set_index('family').loc[['T', 'linear_MLP'], 'value'].to_numpy()
            np.testing.assert_allclose(point, ref, rtol=0, atol=1e-10)
    features = data.units[['u', 'weather_cell', 'sowing_date', 'source', 'en_zone']].copy()
    spatial_ids = days.loc[days.protocol.eq('spatial'), 'u'].unique()
    reference = features[features.u.isin(spatial_ids)].drop_duplicates(['weather_cell', 'sowing_date'])
    tables, contrasts, cutoffs = [], [], []
    for horizon in (120, 90, 150):
        features[f'mean_temperature_{horizon}d_c'] = seasonal_temperature(
            data.raw, data.lengths, days=horizon)
        temperatures = features.set_index('u')[f'mean_temperature_{horizon}d_c']
        edges = np.quantile(temperatures.loc[reference.u], [1 / 3, 2 / 3])
        cutoffs.append(dict(window_days=horizon, lower_c=edges[0], upper_c=edges[1],
                            reference_weather_seasons=len(reference)))
        features[f'condition_{horizon}d'] = temperature_groups(temperatures.to_numpy(), edges)
        grouping = features.set_index('u')[f'condition_{horizon}d']
        for outcome, source, equal_location in (('phenology', days, False), ('exposure', windows, True)):
            for protocol in ('spatial', 'temporal_2011'):
                q = source[source.protocol.eq(protocol)].copy()
                q['condition'] = q.u.map(grouping)
                selections = [('all', q)]
                for source_name, selected in selections:
                    if selected.empty:
                        continue
                    scores, contrast = joint_weather_scores(selected, equal_location=equal_location,
                        replicates=replicates, seed=SEED)
                    meta = dict(outcome=outcome, protocol=protocol, source=source_name, window_days=horizon)
                    for key, value in meta.items():
                        scores[key] = value
                    tables.append(scores)
                    contrasts.append(dict(**meta, **contrast))
    WEATHER.mkdir(parents=True, exist_ok=True)
    frames = dict(weather_scores=pd.concat(tables, ignore_index=True),
                  weather_contrasts=pd.DataFrame(contrasts), temperature_cutoffs=pd.DataFrame(cutoffs),
                  weather_features=features)
    filenames = {}
    for name, frame in frames.items():
        filename = name + ('.csv.gz' if name == 'weather_features' else '.csv')
        frame.to_csv(WEATHER / filename, index=False)
        filenames[name] = filename
    summary = dict(complete=True, published_families=['T', 'linear_MLP'],
        definition='Mean daily (Tmin+Tmax)/2 over first 120 d after sowing; 90/150 d sensitivities',
        grouping='Spatial-validation distinct weather-cell/sowing-date terciles; fixed across designs and models',
        temperature_cutoffs=cutoffs, reference_model_independent=True, post_fit_diagnostic=True,
        phenology_weighting='Equal retained native observation records',
        exposure_weighting='Mean absolute sequence error within location and temperature group; equal locations',
        bootstrap_draws=replicates, bootstrap_unit='Whole weather cell, shared across all temperature groups',
        subgroup_family_size_per_outcome=6, warm_cool_contrast_family_size_per_outcome=2,
        evaluation_scope='Combined observation cohort', original_point_estimates_reconciled=True,
        interpretation='Weather-associated validation differences; neither causal temperature effects nor future accuracy')
    (WEATHER / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    after = {str(p.relative_to(ROOT)): sha(p) for p in sources}
    if before != after:
        raise ValueError('Weather diagnostic inputs changed during computation')
    outputs = {filename: sha(WEATHER / filename) for filename in [*filenames.values(), 'summary.json']}
    proof = dict(complete=True, source_sha256=before, output_sha256=outputs, tables=filenames,
                 bootstrap_draws=replicates, seed=SEED, original_point_estimates_reconciled=True)
    proof_path.write_text(json.dumps(proof, indent=2) + '\n')
    return frames


if __name__ == '__main__':
    prepare()
