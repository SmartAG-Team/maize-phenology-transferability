"""Fixed-weather accounting of flowering-date and duration exposure effects.

This is a conditional, symmetric two-factor accounting, not a variance
decomposition or a probability model. Recorded-window validation and intermodel
disagreement are calculated separately. No fitted model is changed.
"""
from __future__ import annotations

from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd

from data_paths import dataset_file
from model.common.schema import FAMILIES
from research.iowa_beta_qc.data import BASE, ROOT, sha
from research.iowa_beta_qc.day_metrics import clustered_estimates
from research.iowa_beta_qc.europe_exposure import OUT as EUROPE
from simulation.common.weather_store import open_native_inputs

EVIDENCE = ROOT / 'data/simulation_results/earths_future_revision_20261101'
OUT = EVIDENCE / 'timing_exposure'
THRESHOLDS = [25, 30, 35]
SHIFTS = [-10, -5, 0, 5, 10]


class ExposureKernel:
    def __init__(self, tmax, threshold):
        tmax = np.asarray(tmax, float)
        if tmax.ndim != 2 or not np.isfinite(tmax).all():
            raise ValueError('Finite two-dimensional daily Tmax required')
        self.hot = tmax >= threshold
        self.prefix = np.c_[np.zeros(len(tmax), dtype=np.int32),
            self.hot.cumsum(axis=1, dtype=np.int32)]

    def __call__(self, start, end, rows=None):
        start, end = np.asarray(start, float), np.asarray(end, float)
        rows = np.arange(len(self.hot)) if rows is None else np.asarray(rows, int)
        if (start.shape != rows.shape or end.shape != rows.shape or
                not np.isfinite(np.c_[start, end]).all() or
                (start < 0).any() or (end <= start).any() or
                (end > self.hot.shape[1]).any()):
            raise ValueError('Invalid exposure window; no clipping is permitted')
        def integral(at):
            day = np.floor(at).astype(int)
            return self.prefix[rows, day] + (at - day) * self.hot[
                rows, np.minimum(day, self.hot.shape[1] - 1)]
        return integral(end) - integral(start)


def exposure(tmax, start, end, threshold):
    return ExposureKernel(tmax, threshold)(start, end)


def _decompose(kernel, rows, s0, d0, s1, d1):
    e00 = kernel(s0, s0 + d0, rows)
    e10 = kernel(s1, s1 + d0, rows)
    e01 = kernel(s0, s0 + d1, rows)
    e11 = kernel(s1, s1 + d1, rows)
    timing = .5 * ((e10 - e00) + (e11 - e01))
    duration = .5 * ((e01 - e00) + (e11 - e10))
    np.testing.assert_allclose(timing + duration, e11 - e00, atol=1e-10, rtol=0)
    return dict(total=e11 - e00, timing=timing, duration=duration,
        exposure0=e00, exposure1=e11)


def decompose_windows(tmax, s0, d0, s1, d1, threshold):
    s0, d0, s1, d1 = [np.asarray(v, float) for v in [s0, d0, s1, d1]]
    return _decompose(ExposureKernel(tmax, threshold), np.arange(len(s0)), s0, d0, s1, d1)


def _metrics(frame):
    frame = frame.copy()
    for key in ['timing', 'duration', 'total']:
        frame['abs_' + key] = frame[key].abs()
    frame['opposing'] = (frame.timing * frame.duration < -1e-10).astype(float)
    frame['abs_start_shift'] = (frame.s1 - frame.s0).abs()
    frame['abs_duration_shift'] = (frame.d1 - frame.d0).abs()
    return frame


METRICS = ['abs_timing', 'abs_duration', 'abs_total', 'opposing',
    'abs_start_shift', 'abs_duration_shift']


def summarize(records, metadata, *, replicates=2000):
    """Average model pairs within unit, units within location, then locations."""
    result = []
    for (protocol, threshold), group in records.groupby(['protocol', 'threshold_c']):
        for ensemble in ['all_five', 'without_linear']:
            q = group if ensemble == 'all_five' else group[
                group.family0.ne('T') & group.family1.ne('T')]
            per_unit = q.groupby('u')[METRICS].mean().reset_index().merge(
                metadata[['u', 'location_id', 'weather_cell', 'en_zone']],
                on='u', validate='one_to_one')
            if not per_unit.groupby('location_id').weather_cell.nunique().eq(1).all():
                raise ValueError('An observation location spans multiple weather cells')
            locations = per_unit.groupby(['location_id', 'weather_cell', 'en_zone'])[METRICS].mean().reset_index()
            for zone in ['all', *sorted(locations.en_zone.unique())]:
                local = locations if zone == 'all' else locations[locations.en_zone.eq(zone)]
                stats = clustered_estimates(local, local[METRICS].to_numpy(), replicates=replicates)
                for metric, values in zip(METRICS, stats):
                    result.append(dict(protocol=protocol, threshold_c=int(threshold),
                        ensemble=ensemble, en_zone=zone, metric=metric,
                        observation_locations=len(local),
                        sequences=per_unit.u.nunique() if zone == 'all' else
                            per_unit.loc[per_unit.en_zone.eq(zone), 'u'].nunique(), **values))
    return pd.DataFrame(result)


def _write(folder, name, frame):
    frame.to_csv(folder / name, index=False,
        compression={'method': 'gzip', 'mtime': 0} if name.endswith('.gz') else None)


def build(out=OUT, *, replicates=2000):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    design = dict(primary_threshold_c=30, thresholds_c=THRESHOLDS,
        controlled_start_and_duration_shifts_d=SHIFTS,
        control_definition='Shift flowering date and change flowering-to-milk duration independently under fixed daily weather',
        attribution='Symmetric two-factor/Shapley accounting; split interaction equally over the two change orders',
        aggregation='Average comparisons within sequence, sequences within observation location, then equal locations',
        interpretation='Signed accounting contributions and controlled sensitivities, not variance shares or uncertainty probabilities',
        counterfactual_exclusions='All four swapped windows must be positive, finite and within archived weather; never clip',
        bootstrap='2000 whole-weather-cell resamples of location means; conditional on fixed predictions',
        example_selection='Spatial recorded MDS window nearest its median observed exposure, then median duration, then u')
    (out / 'design.json').write_text(json.dumps(design, indent=2) + '\n')
    source_path = EUROPE / 'unit_exposures.csv.gz'
    recorded_path = EVIDENCE / 'observations/native_exposure_records.csv.gz'
    unit_path = dataset_file(BASE, 'units.csv.gz')
    weather_path = dataset_file(BASE, 'native_inputs.npz')
    units = pd.read_csv(unit_path).sort_values('u').reset_index(drop=True)
    assert np.array_equal(units.u, np.arange(len(units))) and units.unit.is_unique
    units['location_id'] = [f'{s}:{lat:.6f}:{lon:.6f}' for s, lat, lon in
        units[['source', 'latitude', 'longitude']].itertuples(index=False, name=None)]
    with open_native_inputs(weather_path) as source:
        weather = source['raw'][:, :, 1].astype(float)
        lengths = source['lengths']
    assert len(weather) == len(units) and (lengths == weather.shape[1]).all()
    horizon = weather.shape[1]
    kernels = {t: ExposureKernel(weather, t) for t in THRESHOLDS}
    saved = pd.read_csv(source_path)
    assert not saved.duplicated(['u', 'family']).any()
    assert saved.groupby('u').family.nunique().eq(5).all()
    identity = saved.merge(units[['u', 'unit', 'weather_cell', 'year']], on='u',
        validate='many_to_one', suffixes=('', '_source'))
    assert all(identity[k].eq(identity[k + '_source']).all() for k in ['unit', 'weather_cell', 'year'])
    start = saved.pivot(index='u', columns='family', values='start_d').reindex(columns=FAMILIES)
    duration = saved.pivot(index='u', columns='family', values='duration_d').reindex(columns=FAMILIES)
    all_u = start.index.to_numpy(int)
    eligible = np.ones(len(start), bool)
    pairs = list(combinations(FAMILIES, 2))
    for a, b in pairs:
        eligible &= ((start[a] + duration[b] <= horizon) &
            (start[b] + duration[a] <= horizon)).to_numpy()
    common_u = all_u[eligible]
    start, duration = start.loc[common_u], duration.loc[common_u]
    replay_max = 0.
    for threshold in THRESHOLDS:
        for family in FAMILIES:
            q = saved[saved.family.eq(family)].set_index('u').loc[common_u]
            replay = kernels[threshold](q.start_d.to_numpy(), q.end_d.to_numpy(), common_u)
            replay_max = max(replay_max, float(np.max(abs(replay - q[f'hot_{threshold}_d'].to_numpy()))))
    assert replay_max < 1e-8
    pair_parts = []
    for threshold in THRESHOLDS:
        for a, b in pairs:
            s0, d0, s1, d1 = [x.to_numpy() for x in
                [start[a], duration[a], start[b], duration[b]]]
            effects = _decompose(kernels[threshold], common_u, s0, d0, s1, d1)
            pair_parts.append(pd.DataFrame(dict(u=common_u, protocol='model_spread',
                threshold_c=threshold, family0=a, family1=b,
                s0=s0, d0=d0, s1=s1, d1=d1, **effects)))
    pairwise = _metrics(pd.concat(pair_parts, ignore_index=True))
    _write(out, 'pairwise_contributions.csv.gz', pairwise)
    print('Historical pairwise decomposition:', len(common_u), 'sequences', flush=True)

    recorded = pd.read_csv(recorded_path)
    observed_parts, exclusions = [], []
    for protocol, q0 in recorded[recorded.threshold_c.eq(30)].groupby('protocol'):
        assert not q0.u.duplicated().any()
        q = q0.copy()
        ok = q[[f + '_window_available' for f in FAMILIES]].all(axis=1).to_numpy(copy=True)
        s0 = q.observed_start.to_numpy(); d0 = (q.observed_end - q.observed_start).to_numpy()
        for family in FAMILIES:
            s1 = q[family + '_start'].to_numpy()
            d1 = q[family + '_end'].to_numpy() - s1
            ok &= np.isfinite(np.c_[s1, d1]).all(1) & (s1 >= 0) & (d1 > 0)
            ok &= (s1 + d0 <= horizon) & (s0 + d1 <= horizon)
        q = q.loc[ok].copy()
        exclusions.append(dict(protocol=protocol, recorded_windows=len(q0),
            eligible_decomposition=len(q), excluded=len(q0)-len(q)))
        for threshold in THRESHOLDS:
            for family in FAMILIES:
                s0 = q.observed_start.to_numpy(); d0 = (q.observed_end - q.observed_start).to_numpy()
                s1 = q[family + '_start'].to_numpy(); d1 = q[family + '_end'].to_numpy() - s1
                effects = _decompose(kernels[threshold], q.u.to_numpy(int), s0, d0, s1, d1)
                archived = recorded[recorded.protocol.eq(protocol) & recorded.threshold_c.eq(threshold)].set_index('u').loc[q.u]
                np.testing.assert_allclose(effects['total'], archived[family + '_exposure_error_days'], atol=1e-8, rtol=0)
                observed_parts.append(pd.DataFrame(dict(u=q.u.to_numpy(), protocol=protocol,
                    threshold_c=threshold, family0='recorded', family1=family,
                    s0=s0, d0=d0, s1=s1, d1=d1, **effects)))
    validation = _metrics(pd.concat(observed_parts, ignore_index=True))
    _write(out, 'recorded_window_contributions.csv.gz', validation)
    _write(out, 'recorded_window_eligibility.csv', pd.DataFrame(exclusions))
    summary = summarize(pd.concat([pairwise, validation], ignore_index=True), units, replicates=replicates)
    _write(out, 'contribution_summary.csv', summary)

    # Controlled sensitivity uses one matched recorded cohort for all 25 changes.
    baseline = recorded[recorded.protocol.eq('spatial') & recorded.threshold_c.eq(30)].copy()
    baseline['s'] = baseline.observed_start
    baseline['d'] = baseline.observed_end - baseline.observed_start
    keep = (baseline.s >= 10) & (baseline.d > 10) & (baseline.observed_end + 20 <= horizon)
    control = baseline.loc[keep].merge(units[['u', 'location_id']], on='u', validate='one_to_one')
    _write(out, 'controlled_baselines.csv.gz', control[['u', 'location_id', 'weather_cell', 'en_zone', 's', 'd']])
    surfaces = []
    for threshold in THRESHOLDS:
        original = kernels[threshold](control.s.to_numpy(), (control.s + control.d).to_numpy(), control.u.to_numpy(int))
        for shift in SHIFTS:
            for extension in SHIFTS:
                value = kernels[threshold]((control.s + shift).to_numpy(),
                    (control.s + shift + control.d + extension).to_numpy(), control.u.to_numpy(int)) - original
                local = control[['location_id', 'en_zone']].copy()
                local['change'] = value; local['absolute_change'] = abs(value)
                local = local.groupby(['location_id', 'en_zone'])[['change', 'absolute_change']].mean().reset_index()
                for zone in ['all', *sorted(local.en_zone.unique())]:
                    one = local if zone == 'all' else local[local.en_zone.eq(zone)]
                    surfaces.append(dict(threshold_c=threshold, en_zone=zone,
                        start_shift_d=shift, duration_change_d=extension,
                        mean_change_d=one.change.mean(), mean_absolute_change_d=one.absolute_change.mean(),
                        locations=len(one)))
    _write(out, 'controlled_sensitivity.csv', pd.DataFrame(surfaces))

    candidates = control[control.en_zone.eq('MDS')].copy()
    candidates['distance_exposure'] = abs(candidates.observed_exposure_days - candidates.observed_exposure_days.median())
    candidates['distance_duration'] = abs(candidates.d - candidates.d.median())
    example = candidates.sort_values(['distance_exposure', 'distance_duration', 'u']).iloc[0]
    ui = int(example.u); s, d = float(example.s), float(example.d)
    examples = []
    for label, shift, extension in [('Recorded', 0, 0), ('Timing +5 d', 5, 0),
            ('Duration +5 d', 0, 5), ('Both +5 d', 5, 5)]:
        e = kernels[30](np.array([s+shift]), np.array([s+shift+d+extension]), np.array([ui]))[0]
        examples.append(dict(case=label, u=ui, start_d=s+shift,
            duration_d=d+extension, end_d=s+shift+d+extension, exposure_d=e))
    _write(out, 'example_windows.csv', pd.DataFrame(examples))
    _write(out, 'example_weather.csv', pd.DataFrame(dict(day_after_sowing=np.arange(horizon), Tmax_C=weather[ui])))
    # Independent fractional-overlap replay, separate from the prefix calculation.
    day = np.arange(horizon)
    independent_max = 0.
    for row in pairwise.iloc[::max(1,len(pairwise)//300)].itertuples():
        hot = weather[row.u] >= row.threshold_c
        e = []
        for ss, dd in [(row.s0,row.d0),(row.s1,row.d0),(row.s0,row.d1),(row.s1,row.d1)]:
            weights = np.maximum(0., np.minimum(day+1,ss+dd)-np.maximum(day,ss))
            e.append(float((weights*hot).sum()))
        expected = [e[3]-e[0], .5*(e[1]-e[0]+e[3]-e[2]), .5*(e[2]-e[0]+e[3]-e[1])]
        independent_max = max(independent_max, max(abs(np.asarray(expected)-[row.total,row.timing,row.duration])))
    assert independent_max < 1e-8
    proof = dict(complete=True, historical_sequences=len(all_u), common_counterfactual_sequences=len(common_u),
        counterfactual_excluded=len(all_u)-len(common_u), recorded_eligibility=exclusions,
        controlled_eligible_sequences=len(control), controlled_excluded_sequences=int((~keep).sum()),
        exposure_replay_max_error_d=replay_max, independent_overlap_sample_max_error_d=independent_max,
        decomposition_residual_max_d=float(abs(pairwise.timing+pairwise.duration-pairwise.total).max()),
        example=dict(u=ui, unit=str(example.unit), source=str(example.source),
            country=str(example.country), en_zone='MDS', year=int(example.year),
            sowing_date=str(example.sowing_date), selection=design['example_selection']),
        definitions=design,
        source_sha256={str(p):sha(p) for p in [source_path, recorded_path, unit_path, weather_path, Path(__file__)]},
        output_sha256={p.name:sha(p) for p in out.iterdir() if p.suffix in ['.csv','.gz']})
    (out/'verification.json').write_text(json.dumps(proof, indent=2)+'\n')
    return proof


if __name__ == '__main__':
    print(json.dumps(build(), indent=2))
