"""Replay historical evidence for the author-selected three model structures.

All predictions and original evidence are immutable inputs. Only model-family
aggregation, ranges, and declared simultaneous-inference families are changed.
"""
from __future__ import annotations

from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd

from data_paths import dataset_file
from research.iowa_beta_qc.data import BASE, sha
from .three_model_config import EVIDENCE, OUT as REVISION_OUT, FAMILIES, BETA_PAIR, COMPARATORS, ZONES
from . import regional_statistics as original_regional
from . import timing_exposure as original_timing

OUT = REVISION_OUT / 'historical'
EXPOSURE_SOURCE = EVIDENCE.parent / 'iowa_europe_exposure_20261031'
METRICS = ('start_d', 'duration_d', 'hot_30_d')
PROTOCOLS = ('random', 'spatial', 'temporal_2011')
ENSEMBLES = (('three_models', FAMILIES), ('beta_pair', BETA_PAIR))


def select_models(frame: pd.DataFrame, *, comparison=False) -> pd.DataFrame:
    """Select model rows or columns while retaining nonmodel identity fields."""
    families = COMPARATORS if comparison else FAMILIES
    q = frame.loc[frame.family.isin(families)].copy() if 'family' in frame else frame.copy()
    prefixes = set(FAMILIES)
    # Family-qualified wide columns use either '__' or a known prediction suffix.
    suffixes = ('_exposure_error_days', '_exposure_days', '_error_days',
                '_date_available', '_window_available', '_start', '_end')
    def keep(column):
        if '__' in column:
            return column.split('__', 1)[0] in prefixes
        for suffix in suffixes:
            if column.endswith(suffix):
                return column[:-len(suffix)] in prefixes or column.startswith('observed_')
        return True
    return q.loc[:, [c for c in q if keep(c)]]


def summarize_historical(records: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Equal-location means and ranges on complete selected-model panels."""
    if records.duplicated(['u', 'family']).any():
        raise ValueError('Duplicate sequence/model records')
    grouped = records.groupby('u', sort=True)
    if set(records.family) != set(FAMILIES) or not grouped.family.nunique().eq(len(FAMILIES)).all():
        raise ValueError('Every sequence must retain all three selected models')
    if not grouped[['location_id', 'en_zone']].nunique().eq(1).all().all():
        raise ValueError('Sequence locations and zones must agree across selected models')
    if not records.groupby('location_id').en_zone.nunique().eq(1).all():
        raise ValueError('Each observation location must retain one environmental zone')
    values = records[['start_d', 'end_d', 'duration_d', 'hot_30_d']].to_numpy(float)
    if (not np.isfinite(values).all() or (records.start_d < 0).any()
            or (records.duration_d <= 0).any() or (records.hot_30_d < 0).any()
            or (records.hot_30_d > records.duration_d + 1e-8).any()
            or not np.allclose(records.end_d - records.start_d, records.duration_d, atol=1e-8, rtol=0)):
        raise ValueError('Invalid historical window or exposure')
    local = records.groupby(['location_id', 'en_zone', 'family']).agg(
        sequences=('u', 'size'), **{k: (k, 'mean') for k in METRICS}).reset_index()
    regional = local.groupby(['en_zone', 'family']).agg(
        locations=('location_id', 'size'), sequences=('sequences', 'sum'),
        **{k: (k, 'mean') for k in METRICS}).reset_index()
    overall = local.groupby('family').agg(locations=('location_id', 'size'),
        sequences=('sequences', 'sum'), **{k: (k, 'mean') for k in METRICS}).reset_index()
    means = pd.concat([regional, overall.assign(en_zone='all')], ignore_index=True)
    beta = means[means.family.eq('nonlinear_T')].set_index('en_zone')
    contrasts = means.copy()
    for key in METRICS:
        contrasts[key] -= contrasts.en_zone.map(beta[key])
    spreads = []
    unit_ranges = []
    for ensemble, families in ENSEMBLES:
        panel = records[records.family.isin(families)]
        unit = panel.groupby(['u', 'location_id', 'en_zone'])[list(METRICS)].agg(
            lambda x: x.max() - x.min()).reset_index()
        unit['ensemble'] = ensemble
        unit_ranges.append(unit)
        location = unit.groupby(['location_id', 'en_zone'])[list(METRICS)].mean().reset_index()
        for zone in ['all', *ZONES]:
            lm = location if zone == 'all' else location[location.en_zone.eq(zone)]
            if lm.empty:
                continue
            rm = means[means.en_zone.eq(zone) & means.family.isin(families)]
            for key in METRICS:
                spreads.append(dict(en_zone=zone, ensemble=ensemble, metric=key, locations=len(lm),
                    mean_sequence_range_d=float(lm[key].mean()),
                    range_of_regional_means_d=float(rm[key].max() - rm[key].min())))
    metadata = records.groupby('location_id')[['source', 'latitude', 'longitude', 'en_zone']].first()
    primary_unit = unit_ranges[0]
    locations = primary_unit.groupby('location_id').agg(units=('u', 'size'),
        range_d=('hot_30_d', 'mean'), start_range_d=('start_d', 'mean'),
        duration_range_d=('duration_d', 'mean')).join(metadata)
    exposure = local.pivot(index='location_id', columns='family', values='hot_30_d')
    locations['mlp_minus_beta_d'] = exposure.residual_MLP - exposure.nonlinear_T
    return dict(location_means=local, regional_means=means, regional_contrasts=contrasts,
        regional_spread=pd.DataFrame(spreads), location_model_ranges=locations.reset_index(),
        unit_model_ranges=pd.concat(unit_ranges, ignore_index=True))


def contribution_summary(records, metadata, *, replicates=2000):
    """Selected comparisons, then equal sequences and equal observation locations."""
    is_pair = records.protocol.eq('model_spread')
    valid_pair = records.family0.isin(FAMILIES) & records.family1.isin(FAMILIES)
    valid_recorded = records.family0.eq('recorded') & records.family1.isin(FAMILIES)
    selected = records[(is_pair & valid_pair) | (~is_pair & valid_recorded)].copy()
    if selected.empty:
        raise ValueError('No selected timing/duration comparisons')
    for (protocol, threshold), group in selected.groupby(['protocol', 'threshold_c']):
        expected = len(list(combinations(FAMILIES, 2))) if protocol == 'model_spread' else len(FAMILIES)
        if not group.groupby('u').size().eq(expected).all():
            raise ValueError('Every sequence must retain all selected comparisons')
        if group.duplicated(['u', 'family0', 'family1']).any():
            raise ValueError('Duplicate timing/duration comparisons')
    result = original_timing.summarize(selected, metadata, replicates=replicates)
    result['ensemble'] = result.ensemble.map({'all_five': 'three_models', 'without_linear': 'beta_pair'})
    result['comparisons_per_sequence'] = [
        (3 if ensemble == 'three_models' else 1) if protocol == 'model_spread'
        else (3 if ensemble == 'three_models' else 2)
        for protocol, ensemble in result[['protocol', 'ensemble']].itertuples(index=False, name=None)]
    return result


def _write(name, table):
    compressed = name in {'unit_exposures', 'day_predictions', 'location_gains',
        'sequence_gains', 'unit_model_ranges', 'unit_availability', 'native_exposure_records',
        'location_absolute_errors'}
    filename = name + ('.csv.gz' if compressed else '.csv')
    table.to_csv(OUT / filename, index=False,
        compression={'method': 'gzip', 'mtime': 0} if compressed else None)
    return filename


def _regional_inference(location, *, replicates, seed):
    columns = [(metric, family) for metric in METRICS for family in COMPARATORS]
    frame = location[['location_id', 'weather_cell', 'source', 'latitude', 'longitude', 'en_zone']].copy()
    values = location[[f'{family}__{metric}' for metric, family in columns]].to_numpy(float)
    effects, interactions = [], []
    for method, width, offset in original_regional.METHODS:
        groups = frame.weather_cell.to_numpy() if not width else original_regional.spatial_blocks(frame, width, offset)
        if method == 'weather_cell' and replicates == 4000 and seed == 20261110:
            with np.load(EVIDENCE / 'regional_statistics/primary_draws.npz') as saved:
                keep = np.isin(saved['family'], COMPARATORS)
                point, draws = saved['point'][keep], saved['draws'][:, keep]
                keys = [(str(z), columns.index((str(m), str(f)))) for z, m, f
                    in zip(saved['zone'][keep], saved['metric'][keep], saved['family'][keep])]
            independent = np.concatenate([values[frame.en_zone.eq(zone)].mean(axis=0)
                for zone in sorted(frame.en_zone.unique())])
            np.testing.assert_allclose(point, independent, atol=1e-11, rtol=0)
        else:
            point, draws, keys = original_regional.regional_draws(frame, values, groups=groups,
                replicates=replicates, seed=seed)
        effects.append(original_regional._table(point, draws, keys, columns, frame, groups, method))
        ip, idraws, ikeys = original_regional.interaction_draws(point, draws, keys)
        interactions.append(original_regional._table(ip, idraws, ikeys, columns, frame, groups, method, True))
        if method == 'weather_cell':
            np.savez_compressed(OUT / 'primary_draws.npz', point=point, draws=draws,
                zone=np.array([z for z, j in keys]), metric=np.array([columns[j][0] for z, j in keys]),
                family=np.array([columns[j][1] for z, j in keys]))
        print('Selected historical inference: ' + method, flush=True)
    return pd.concat(effects, ignore_index=True), pd.concat(interactions, ignore_index=True)


def _rank_selected_native(frame):
    q = select_models(frame)
    q['mae_rank'] = np.nan
    keys = ['protocol', 'threshold_c', 'outcome']
    use = q.metric.eq('mae_days')
    q.loc[use, 'mae_rank'] = q.loc[use].groupby(keys, dropna=False).value.rank(method='min')
    return q


def prepare(*, replicates=4000, timing_replicates=2000, seed=20261110, force=False):
    """Return source/output-bound selected-model historical DataFrames."""
    OUT.mkdir(parents=True, exist_ok=True)
    units_path = dataset_file(BASE, 'units.csv.gz')
    source_files = [
        EXPOSURE_SOURCE / 'unit_exposures.csv.gz', EXPOSURE_SOURCE / 'unit_availability.csv.gz',
        EVIDENCE / 'model_choice/location_means.csv', EVIDENCE / 'model_choice/regional_means.csv',
        EVIDENCE / 'regional_statistics/location_contrasts.csv',
        EVIDENCE / 'regional_statistics/primary_draws.npz',
        EVIDENCE / 'timing_exposure/pairwise_contributions.csv.gz',
        EVIDENCE / 'timing_exposure/recorded_window_contributions.csv.gz',
        EVIDENCE / 'timing_exposure/recorded_window_eligibility.csv',
        EVIDENCE / 'timing_exposure/window_prediction_scores.csv',
        EVIDENCE / 'timing_exposure/controlled_sensitivity.csv',
        EVIDENCE / 'timing_exposure/example_windows.csv', EVIDENCE / 'timing_exposure/example_weather.csv',
        EVIDENCE / 'observations/native_exposure_scores.csv', EVIDENCE / 'observations/native_exposure_records.csv.gz',
        EVIDENCE / 'accuracy_exposure/joint_means.csv', EVIDENCE / 'accuracy_exposure/quadrant_fractions.csv',
        EVIDENCE / 'accuracy_exposure/location_gains.csv.gz', EVIDENCE / 'accuracy_exposure/common_support.csv',
        EVIDENCE / 'accuracy_exposure/source_support.csv', EVIDENCE / 'source_balance/evaluation_scores.csv',
        EVIDENCE / 'source_balance/evaluation_support.csv',
        EVIDENCE / 'supplement_visuals/location_absolute_errors.csv.gz',
        EVIDENCE / 'concise_supplement/composition_same_support.csv',
        BASE / 'analysis/day_overall.csv', BASE / 'analysis/day_predictions.csv.gz', units_path,
        Path(original_regional.__file__), Path(original_timing.__file__),
        Path(original_timing.clustered_estimates.__code__.co_filename),
        Path(__file__).with_name('three_model_config.py'), Path(__file__),
    ]
    hashes = {str(p): sha(p) for p in source_files}
    config = dict(families=list(FAMILIES), comparators=list(COMPARATORS), protocols=list(PROTOCOLS),
        replicates=replicates, timing_replicates=timing_replicates, seed=seed,
        methods=original_regional.METHODS)
    config = json.loads(json.dumps(config))
    proof_path = OUT / 'verification.json'
    if proof_path.is_file() and not force:
        proof = json.loads(proof_path.read_text())
        if (proof.get('source_sha256') == hashes and proof.get('config') == config
                and all((OUT / p).is_file() and sha(OUT / p) == h
                        for p, h in proof.get('output_sha256', {}).items())):
            return {name: pd.read_csv(OUT / filename) for name, filename in proof['tables'].items()}
    records = select_models(pd.read_csv(EXPOSURE_SOURCE / 'unit_exposures.csv.gz'))
    availability = select_models(pd.read_csv(EXPOSURE_SOURCE / 'unit_availability.csv.gz'))
    support = availability.pivot(index='u', columns='family', values='available').reindex(columns=FAMILIES)
    if support.isna().any().any():
        raise ValueError('Historical model availability must contain each selected model')
    common = support.all(axis=1)
    np.testing.assert_array_equal(support.index[common], np.sort(records.u.unique()))
    if not availability.groupby('u').common_available.nunique().eq(1).all():
        raise ValueError('Original historical common availability disagrees across rows')
    np.testing.assert_array_equal(common.to_numpy(),
        availability.groupby('u', sort=True).common_available.first().to_numpy())
    availability['common_available'] = availability.u.map(common)
    tables = summarize_historical(records)
    for name in ['location_means', 'regional_means']:
        old = select_models(pd.read_csv(EVIDENCE / 'model_choice' / (name + '.csv')))
        keys = ['location_id', 'en_zone', 'family'] if name == 'location_means' else ['en_zone', 'family']
        new = tables[name].sort_values(keys).reset_index(drop=True)
        old = old.sort_values(keys).reset_index(drop=True)
        pd.testing.assert_frame_equal(new, old, check_dtype=False, atol=1e-10, rtol=0)
    location = select_models(pd.read_csv(EVIDENCE / 'regional_statistics/location_contrasts.csv'), comparison=True)
    effects, interactions = _regional_inference(location, replicates=replicates, seed=seed)
    expected_effect = len(COMPARATORS) * len(ZONES) * len(METRICS)
    expected_interaction = len(COMPARATORS) * (len(ZONES) - 1) * len(METRICS)
    assert effects.family_size.eq(expected_effect).all()
    assert interactions.family_size.eq(expected_interaction).all()
    # Replay every regional point from independently aggregated selected predictions.
    replay = effects[effects.method.eq('weather_cell')].merge(tables['regional_contrasts'],
        on=['en_zone', 'family'], validate='many_to_one', suffixes=('', '_mean'))
    for metric in METRICS:
        q = replay[replay.metric.eq(metric)]
        np.testing.assert_allclose(q.value, q[metric], atol=1e-10, rtol=0)
    tables.update(regional_effects=effects, regional_interactions=interactions,
        location_contrasts=location, unit_exposures=records, unit_availability=availability)
    units = pd.read_csv(units_path, usecols=['u', 'source', 'latitude', 'longitude', 'weather_cell', 'en_zone'])
    units['location_id'] = [f'{s}:{lat:.6f}:{lon:.6f}' for s, lat, lon in
        units[['source', 'latitude', 'longitude']].itertuples(index=False, name=None)]
    pieces = []
    for filename in ['pairwise_contributions.csv.gz', 'recorded_window_contributions.csv.gz']:
        part = pd.read_csv(EVIDENCE / 'timing_exposure' / filename)
        if filename.startswith('pairwise'):
            part = part[part.family0.isin(FAMILIES) & part.family1.isin(FAMILIES)]
        else:
            part = part[part.family1.isin(FAMILIES)]
        pieces.append(part)
    combined = pd.concat(pieces, ignore_index=True)
    np.testing.assert_array_equal(np.sort(pieces[0].u.unique()), np.sort(records.u.unique()))
    tables['contribution_summary'] = contribution_summary(combined, units, replicates=timing_replicates)
    print('Selected timing/duration summaries complete', flush=True)
    predictions = pd.read_csv(BASE / 'analysis/day_predictions.csv.gz')
    selected_errors = predictions[[f + '_error_days' for f in FAMILIES]].to_numpy(float)
    common3 = np.isfinite(selected_errors).all(axis=1)
    np.testing.assert_array_equal(common3, predictions.common_finite.to_numpy())
    support_rows = []
    for protocol, group in predictions.groupby('protocol', sort=True):
        mask = np.isfinite(group[[f + '_error_days' for f in FAMILIES]].to_numpy(float)).all(axis=1)
        support_rows.append(dict(protocol=protocol, eligible_records=len(group), common_records=int(mask.sum()),
            weather_cells=int(group.loc[mask].weather_cell.nunique()),
            same_original_support=bool(np.array_equal(mask, group.common_finite.to_numpy()))))
    expected_counts = {'random': 218901, 'spatial': 218728, 'temporal_2011': 80273}
    for row in support_rows:
        if row['protocol'] in expected_counts:
            assert row['common_records'] == expected_counts[row['protocol']]
    predictions = select_models(predictions)
    predictions['common_finite'] = common3
    original_overall = pd.read_csv(BASE / 'analysis/day_overall.csv')
    overall = select_models(original_overall)
    for row in overall.itertuples():
        panel = predictions[predictions.protocol.eq(row.protocol)]
        error = panel.loc[panel.common_finite, row.family + '_error_days'].to_numpy(float)
        point = (float(abs(error).mean()) if row.metric == 'mae_days' else
            float(error.mean()) if row.metric == 'bias_days' else
            float(panel[row.family + '_error_days'].notna().mean()))
        np.testing.assert_allclose(point, row.value, atol=1e-10, rtol=0)
    tables['overall_scores'] = overall[overall.protocol.isin(PROTOCOLS)].copy()
    tables['later_year_sensitivity'] = overall[~overall.protocol.isin(PROTOCOLS)].copy()
    tables['day_predictions'] = predictions
    tables['day_common_support'] = pd.DataFrame(support_rows)
    for key, relative in [
        ('window_prediction_scores', 'timing_exposure/window_prediction_scores.csv'),
        ('joint_means', 'accuracy_exposure/joint_means.csv'),
        ('quadrant_fractions', 'accuracy_exposure/quadrant_fractions.csv'),
        ('location_gains', 'accuracy_exposure/location_gains.csv.gz'),
        ('evaluation_scores', 'source_balance/evaluation_scores.csv'),
        ('native_exposure_records', 'observations/native_exposure_records.csv.gz'),
        ('location_absolute_errors', 'supplement_visuals/location_absolute_errors.csv.gz'),
        ('composition_same_support', 'concise_supplement/composition_same_support.csv'),
    ]:
        tables[key] = select_models(pd.read_csv(EVIDENCE / relative), comparison=key in {'joint_means', 'quadrant_fractions'})
    tables['native_exposure_scores'] = _rank_selected_native(pd.read_csv(EVIDENCE / 'observations/native_exposure_scores.csv'))
    for key, relative in [
        ('recorded_window_eligibility', 'timing_exposure/recorded_window_eligibility.csv'),
        ('accuracy_common_support', 'accuracy_exposure/common_support.csv'),
        ('accuracy_source_support', 'accuracy_exposure/source_support.csv'),
        ('controlled_sensitivity', 'timing_exposure/controlled_sensitivity.csv'),
        ('example_windows', 'timing_exposure/example_windows.csv'),
        ('example_weather', 'timing_exposure/example_weather.csv'),
        ('evaluation_support', 'source_balance/evaluation_support.csv'),
    ]:
        tables[key] = select_models(pd.read_csv(EVIDENCE / relative))
    # The unchanged recorded cohorts support every selected model and swapped window.
    for protocol, group in pieces[1].groupby('protocol'):
        n = int(group.u.nunique())
        eligibility = tables['recorded_window_eligibility'].set_index('protocol').loc[protocol]
        assert n == int(eligibility.eligible_decomposition)
    native = tables['native_exposure_records']
    native_fields = [family + suffix for family in FAMILIES
        for suffix in ['_start', '_end', '_exposure_error_days']]
    assert np.isfinite(native[native_fields].to_numpy(float)).all()
    assert native[[f + '_window_available' for f in FAMILIES]].all().all()
    excluded_models = set(original_overall.family) - set(FAMILIES)
    for name, table in tables.items():
        assert not any(model in column for model in excluded_models for column in table.columns), name
        for column in ['family', 'family0', 'family1']:
            if column in table:
                assert not table[column].isin(excluded_models).any(), name
    filenames = {name: _write(name, table) for name, table in tables.items()}
    summary = dict(complete=True, families=list(FAMILIES), comparators=list(COMPARATORS),
        historical_sequences=int(records.u.nunique()), observation_locations=int(records.location_id.nunique()),
        historical_eligible_sequences=len(support), common_selected_model_support_exactly_verified=True,
        selected_overall_scores_independently_replayed=True,
        only_selected_model_families_in_outputs=True,
        recorded_window_common_sequences=native.groupby('protocol').u.nunique().astype(int).to_dict(),
        date_record_common_support=expected_counts, regional_family_size=expected_effect,
        interaction_family_size=expected_interaction, regional_bootstrap_replicates=replicates,
        timing_bootstrap_replicates=timing_replicates, regional_seed=seed,
        timing_seed=17029, regional_bootstrap='Shared positive whole-cluster Exp(1) multiplier draws',
        regional_intervals='Fixed-SE maximum standardized deviation; selected family 60 regional effects and 54 direct regional interactions',
        timing_bootstrap='Whole-weather-cell resampling after equal observation-location aggregation; pointwise percentile 95% intervals',
        aggregation='Average selected model pairs within sequence, sequences within source-specific observation location, then equal locations',
        ensembles={'three_models': list(FAMILIES), 'beta_pair': list(BETA_PAIR)},
        model_spread_pairs={'three_models': 3, 'beta_pair': 1},
        recorded_window_models={'three_models': 3, 'beta_pair': 2},
        original_pointwise_intervals_retained=['overall_scores', 'window_prediction_scores',
            'native_exposure_scores', 'joint_means', 'quadrant_fractions', 'evaluation_scores'],
        conditional_scope='All summaries condition on unchanged fitted predictions, fixed weather and retained observation composition',
        minimum_primary_regional_weather_cells=int(effects.loc[effects.method.eq('weather_cell'), 'clusters'].min()),
        median_location_three_model_exposure_range_d=float(tables['location_model_ranges'].range_d.median()),
        percentile90_location_three_model_exposure_range_d=float(tables['location_model_ranges'].range_d.quantile(.9)),
        zero_range_locations=int(tables['location_model_ranges'].range_d.eq(0).sum()),
        no_model_fits_performed=True, original_sources_unchanged=True)
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    # Bind all source inputs again after execution so accidental source mutation cannot pass.
    assert {str(p): sha(p) for p in source_files} == hashes
    output_files = [*filenames.values(), 'primary_draws.npz', 'summary.json']
    proof = dict(complete=True, config=config, tables=filenames,
        source_sha256=hashes, output_sha256={name: sha(OUT / name) for name in output_files})
    proof_path.write_text(json.dumps(proof, indent=2) + '\n')
    return tables


if __name__ == '__main__':
    prepare()
    print((OUT / 'summary.json').read_text())
