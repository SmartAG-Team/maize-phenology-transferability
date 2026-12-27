"""Independent group, prefix, artifact and seventeen-stage inference checks."""

from data_paths import release_directory

from data_paths import dataset_file
from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from . import STAGES, VERSION
from research.iowa_beta_qc.data import BASE, ROOT, load, sha
from model.common.schema import FAMILIES
from .runner import design, experiment_design, split, fit_signature, dump
from .provenance import verify_existing_case
from model.api import IowaModel, load as load_model, predict, save_family_indexes


def _check_teacher_memberships(fitting, units, admitted, train, validation):
    """Audit nested selection, refit and held memberships against original units."""
    indexed = units.set_index('u')
    result = {}
    for phase, allowed in [('inner', set(train)), ('final', set(np.r_[train, validation]))]:
        phase_labels = admitted[admitted.u.isin(allowed)]
        eligible = set(phase_labels.u.astype(int))
        held_parts = []
        rows = fitting['teacher_memberships'][phase]
        for teacher in rows:
            if teacher['status'] == 'no_excluded_block_teacher_possible':
                assert len(set(indexed.loc[sorted(eligible), 'block'].astype(str))) < 2
                continue
            groups = [set(teacher[key]) for key in ['selection_fit_units', 'selection_tune_units', 'held_units']]
            selection_fit, selection_tune, held = groups
            fit = set(teacher['fit_units'])
            for i, group in enumerate(groups):
                assert group <= eligible
                for other in groups[i + 1:]:
                    assert group.isdisjoint(other), (phase, 'nested teacher unit overlap')
            assert selection_fit | selection_tune == fit
            assert fit.isdisjoint(held) and fit | held == eligible
            block_groups = []
            for key, members in [('selection_fit_blocks', selection_fit),
                    ('selection_tune_blocks', selection_tune), ('held_blocks', held), ('fit_blocks', fit)]:
                blocks = set(indexed.loc[sorted(members), 'block'].astype(str))
                assert set(teacher[key]) == blocks, (phase, key)
                block_groups.append(blocks)
            for i, group in enumerate(block_groups[:3]):
                for other in block_groups[i + 1:3]:
                    assert group.isdisjoint(other), (phase, 'nested teacher block overlap')
            assert block_groups[0] | block_groups[1] == block_groups[3]
            assert teacher['baseline_family'] == 'nonlinear_T'
            assert teacher['declared_max_updates'] == fitting['max_updates']
            assert 0 < teacher['selected_steps'] <= teacher['declared_max_updates']
            assert teacher['response'] == 'beta'
            trials = teacher['selection_candidates']
            if teacher['selection_status'] == 'nested_source_validation':
                assert selection_tune and set(t['curvature'] for t in trials) == {.25, .5, 1., 2., 4.}
                selected = min(trials, key=lambda t: (t['invalid_fraction'], t['combined_selection_loss']))
                assert teacher['curvature'] == selected['curvature']
                assert teacher['selected_steps'] == selected['selected_steps']
                tuning_labels = int(phase_labels.u.isin(selection_tune).sum())
                for trial in trials:
                    assert trial['labels'] == tuning_labels
                    assert all(row['labels'] == tuning_labels for row in trial['candidates'])
                    fitted_checkpoints = [row for row in trial['candidates'] if row['selection_eligible']]
                    assert all(row['step'] > 0 for row in fitted_checkpoints)
                    best = min(fitted_checkpoints, key=lambda row:
                        (row['invalid_fraction'], row['combined_selection_loss']))
                    assert trial['selected_steps'] == best['step']
            else:
                assert not selection_tune and not trials
                assert teacher['curvature'] == 1.
                assert teacher['selected_steps'] == fitting['max_updates']
            held_parts.append(held)
        if held_parts:
            assert set.union(*held_parts) == eligible
            assert sum(map(len, held_parts)) == len(eligible)
        result[phase] = dict(teachers=len(rows), eligible_units=len(eligible),
            pairwise_disjoint_selection_and_held_units=True,
            pairwise_disjoint_selection_and_held_blocks=True,
            selection_union_equals_teacher_training=True,
            held_partitions_cover_phase_source=True,
            curvature_and_update_selection_exclude_held=True,
            declared_budget_independent_of_held=True)
    return result


def _check_residual_baselines(bundle):
    reference = bundle['models']['nonlinear_T']
    assert reference['kind'] == 'thermal'
    assert reference['response'] == 'beta' and reference['calibration_updates'] > 0
    assert bundle['models']['T']['response'] == 'linear'
    assert bundle['models']['T']['calibration_updates'] > 0
    for family in ['residual_RF', 'residual_MLP']:
        baseline = bundle['models'][family]['base']
        assert baseline['kind'] == reference['kind']
        assert baseline['response'] == 'beta'
        assert baseline['curvature'] == reference['curvature']
        np.testing.assert_array_equal(baseline['thresholds'], reference['thresholds'])
        selected = bundle['receipts']['selected'][family]
        assert selected['baseline_family'] == 'nonlinear_T'
        assert selected['baseline_response'] == 'beta'
        assert selected['baseline_curvature'] == reference['curvature']
    assert bundle['receipts']['residual_baseline_family'] == 'nonlinear_T'
    assert bundle['receipts']['residual_baseline_response'] == 'beta'
    assert bundle['receipts']['residual_baseline_curvature'] == reference['curvature']
    return dict(families=['residual_RF', 'residual_MLP'], baseline_family='nonlinear_T',
        curvature=float(reference['curvature']), identical_fitted_curvature_and_thresholds=True,
        positive_calibration_updates=True)


def verify(base=BASE, sample=32, partial=False, report_dir=None):
    data = load(base)
    base = release_directory(base)
    records = []
    missing = []
    for case in experiment_design(base):
        folder = base / 'fits' / case.name
        if not (folder / 'complete.json').exists():
            missing.append(case.name)
            continue
        receipt = json.loads((folder / 'complete.json').read_text())
        verify_existing_case(folder, dataset_manifest=(dataset_file(base, 'manifest.json')))
        from model.common.state import _device
        replay_device = _device()
        train, validation, test, excluded = split(data.units, case)
        assert receipt['complete']
        for left, right in [(train, validation), (train, test), (validation, test)]:
            assert set(left).isdisjoint(right)
            assert set(data.units.loc[left, 'random_group']).isdisjoint(data.units.loc[right, 'random_group'])
        membership = pd.read_csv(folder / 'memberships.csv.gz')
        for role, ids in [('training', train), ('validation', validation), ('test', test), ('excluded', excluded)]:
            np.testing.assert_array_equal(membership.loc[membership.role.eq(role), 'u'], ids)
        record = dict(case=case.name, group_overlap=0, source_units=len(train)+len(validation), test_units=len(test),
            fitting_device=receipt['signature']['device'],replay_device=replay_device)
        if case.protocol == 'spatial':
            source_xy = data.units.loc[np.r_[train, validation], ['x_m', 'y_m']].to_numpy()
            target_xy = data.units.loc[test, ['x_m', 'y_m']].drop_duplicates().to_numpy()
            minimum = float(cKDTree(target_xy).query(source_xy)[0].min())
            assert minimum >= 25000-1e-7
            record['minimum_source_target_distance_m'] = minimum
        if case.protocol == 'temporal':
            assert data.units.loc[np.r_[train, validation], 'year'].max() < case.cutoff
            assert data.units.loc[test, 'year'].min() >= case.cutoff
            record['temporal_cutoff'] = case.cutoff
        indexes = save_family_indexes(folder / 'bundle.pkl')
        for family,path in zip(FAMILIES,indexes):
            index=json.loads(path.read_text())
            assert index['family']==family and index['stage_order']==list(STAGES)
            assert index['bundle_sha256']==sha(folder / 'bundle.pkl')
        model = load_model(indexes[0])
        fitting = model.bundle['receipts']
        source = set(np.r_[train, validation])
        assert set(fitting['normalization_units']) <= source
        assert set(fitting['final_source_units']) <= source
        assert fitting['stage_order'] == list(STAGES)
        assert fitting['created_exact_dates_from_visits'] == 0 and fitting['observed_phase_input'] is False
        fitting_lengths = data.lengths.copy()
        if case.protocol=='temporal':
            cutoff=pd.Timestamp(f'{case.cutoff}-01-01')
            ids = np.array(sorted(source), int)
            prefix = (cutoff - pd.to_datetime(data.units.loc[ids, 'sowing_date'])).dt.days.to_numpy()
            fitting_lengths[ids] = np.minimum(fitting_lengths[ids], np.maximum(prefix, 0))
            assert (pd.to_datetime(data.units.loc[ids, 'sowing_date']) +
                pd.to_timedelta(fitting_lengths[ids] - 1, unit='D') < cutoff).all()
            assert receipt['temporal_weather_prefixes_enforced']
        admitted=data.labels[data.labels.u.isin(source) &
            (data.labels.elapsed_days.to_numpy() < fitting_lengths[data.labels.u.to_numpy(int)])].copy()
        assert set(fitting['final_source_units']) == set(admitted.u)
        assert set(fitting['normalization_units']) == set(admitted.u)
        for prefix, selected_units in [('source', source), ('fitting', set(train)), ('tuning', set(validation))]:
            selected_labels = admitted[admitted.u.isin(selected_units)]
            assert selected_labels.source.eq('DWD').sum() == fitting[prefix + '_date_rows']
            assert selected_labels.source.eq('C2D2').sum() == fitting[prefix + '_visit_rows']
        if case.protocol=='temporal':
            assert pd.to_datetime(admitted.observation_date).lt(cutoff).all()
            assert admitted.source.eq('DWD').sum()==fitting['source_date_rows']
            assert admitted.source.eq('C2D2').sum()==fitting['source_visit_rows']
            record.update(temporal_event_counts_checked=True,temporal_normalization_prefix_checked=True)
        from model.common.features import weekly_features
        ids=np.asarray(fitting['normalization_units'],int)
        features=weekly_features(data.raw[ids])
        valid=np.arange(features.shape[1])[None,:]*7<fitting_lengths[ids,None]
        expected=features[valid].astype(float)
        for norm in [model.bundle['normalization'], model.bundle['models']['thermal_transformer']['normalizer']]:
            assert set(norm['source_units']) == set(ids)
            np.testing.assert_allclose(norm['mean'],expected.mean(0),rtol=0,atol=1e-10)
            np.testing.assert_allclose(norm['scale'],expected.std(0).clip(.05),rtol=0,atol=1e-10)
        record['source_only_normalizer_checked'] = True
        record['teacher_checks'] = _check_teacher_memberships(fitting, data.units, admitted, train, validation)
        record['residual_baseline_check'] = _check_residual_baselines(model.bundle)
        rng = np.random.default_rng(17)
        selected = []
        for source_name in ['DWD', 'C2D2']:
            eligible = data.units.loc[data.units.u.isin(test) & data.units.source.eq(source_name), 'u'].to_numpy(int)
            if len(eligible):
                selected.extend(rng.choice(eligible, min(sample//2, len(eligible)), replace=False).tolist())
        selected = np.unique(selected)
        with np.load(folder / 'stage_schedules.npz') as archive:
            order = {int(u): k for k, u in enumerate(archive['u'])}
            errors = {}
            for family in FAMILIES:
                expected = archive[family][[order[int(u)] for u in selected]]
                actual = predict(IowaModel(family, model.bundle), data.raw, data.lengths, data.context, data.units, selected)
                assert actual.shape == (len(selected), 17)
                np.testing.assert_array_equal(np.isfinite(actual), np.isfinite(expected))
                finite = np.isfinite(actual)
                difference = float(np.max(abs(actual[finite] - expected[finite]))) if finite.any() else 0.
                tolerance = .02 if family == 'thermal_transformer' else .0002
                np.testing.assert_allclose(actual, expected, rtol=0, atol=tolerance, equal_nan=True)
                assert (np.diff(actual, axis=1)[np.isfinite(np.diff(actual, axis=1))] >= -1e-6).all()
                errors[family] = difference
        record.update(replayed_units=len(selected), families=len(FAMILIES), all_stages=17, max_absolute_day_differences=errors,
            bundle_sha256=sha(folder / 'bundle.pkl'), complete_sha256=sha(folder / 'complete.json'))
        records.append(record)
        print(json.dumps(record), flush=True)
    if missing and not partial:
        raise ValueError('Incomplete cases: ' + ', '.join(missing))
    result = dict(complete=not missing, version=VERSION, cases=len(records), expected_cases=len(experiment_design(base)),
        missing=missing, checks=records,
        model_families=len(FAMILIES), stage_order=list(STAGES), no_training_performed=True,
        source_data_manifest_sha256=sha((dataset_file(base, 'manifest.json'))))
    dump((Path(report_dir) if report_dir is not None else base / 'analysis') / 'model_replay_verification.json', result)
    return result


def independent_metrics(base=BASE):
    """Reconstruct every day error from archived schedules and original labels.

    This path does not import the day-metric interval or aggregation helpers.
    It independently checks common support, raw errors, availability and every
    published overall, stage, EN and matched-protocol point estimate. Confidence
    intervals are outside this arithmetic replay; bootstrap mechanics have their
    own focused tests.
    """
    base = release_directory(base)
    destination = base / 'analysis'
    labels_path = (dataset_file(base, 'labels.csv.gz'))
    labels = pd.read_csv(labels_path, usecols=['label_id', 'u', 'source', 'weather_cell',
        'stage_index', 'elapsed_days'])
    assert labels.label_id.is_unique
    local_mapping = (dataset_file(base, 'en_reference_cells.csv'))
    mapping_path = local_mapping if local_mapping.exists() else ROOT / 'data/other/environmental_zones/reference_cell_en_zones.csv'
    mapping = pd.read_csv(mapping_path, usecols=['weather_cell', 'en_zone'])
    assert mapping.weather_cell.is_unique
    pieces, input_hashes = [], {str(labels_path): sha(labels_path), str(mapping_path): sha(mapping_path)}
    for case in experiment_design(base):
        folder = base / 'fits' / case.name
        receipt = json.loads((folder / 'complete.json').read_text())
        assert receipt['complete'] and receipt['signature']['version'] == VERSION
        schedule_path = folder / 'stage_schedules.npz'
        assert sha(schedule_path) == receipt['files']['stage_schedules.npz']
        input_hashes[str(schedule_path)] = sha(schedule_path)
        with np.load(schedule_path) as archive:
            assert tuple(archive['stage_order']) == STAGES
            lookup = pd.Index(archive['u'])
            assert lookup.is_unique
            q = labels[labels.u.isin(lookup)].copy()
            at = lookup.get_indexer(q.u)
            rows = np.arange(len(q))
            stages = q.stage_index.to_numpy(int)
            days = q.elapsed_days.to_numpy(float)
            visits = q.source.eq('C2D2').to_numpy()
            assert q.source.isin(['DWD', 'C2D2']).all()
            assert np.isfinite(days).all() and ((days >= 0) & (days <= 366)).all()
            for family in FAMILIES:
                schedule = archive[family][at]
                lower = schedule[rows, stages].astype(float)
                upper = np.full(len(q), np.inf)
                nonterminal = stages < len(STAGES) - 1
                upper[nonterminal] = schedule[rows[nonterminal], stages[nonterminal] + 1]
                # The archived window ends at day366; missing next events are
                # right-censored only inside that observed window.
                upper[~np.isfinite(upper) & nonterminal & (days >= 0) & (days <= 366)] = np.inf
                valid = np.isfinite(lower) & ((upper >= lower) | ~visits)
                error = lower - days
                earlier = visits & (days < lower)
                compatible = visits & (days >= lower) & (days <= upper)
                later = visits & (days > upper)
                error[earlier] = lower[earlier] - days[earlier]
                error[compatible] = 0.
                error[later] = upper[later] - days[later]
                error[~valid] = np.nan
                q[family + '_error_days'] = error
                q[family + '_date_available'] = np.isfinite(lower)
                q[family + '_window_available'] = np.isfinite(error)
        q['protocol'] = case.protocol + (f'_{case.cutoff}' if case.cutoff else '')
        pieces.append(q)
    computed = pd.concat(pieces, ignore_index=True).merge(mapping, on='weather_cell', validate='many_to_one')
    assert computed.en_zone.notna().all() and not computed.duplicated(['protocol', 'label_id']).any()
    error_columns = [family + '_error_days' for family in FAMILIES]
    computed['common_finite'] = np.isfinite(computed[error_columns]).all(axis=1)
    wide_path = destination / 'day_predictions.csv.gz'
    wide = pd.read_csv(wide_path)
    assert not wide.duplicated(['protocol', 'label_id']).any()
    aligned = computed.merge(wide, on=['protocol', 'label_id'], suffixes=('_computed', '_saved'),
        validate='one_to_one', how='outer', indicator=True)
    assert aligned['_merge'].eq('both').all()
    for column in ['u', 'source', 'weather_cell', 'stage_index', 'elapsed_days', 'en_zone', 'common_finite']:
        np.testing.assert_array_equal(aligned[column + '_computed'], aligned[column + '_saved'])
    maximum_error_difference = 0.
    for family in FAMILIES:
        a = aligned[family + '_error_days_computed'].to_numpy(float)
        b = aligned[family + '_error_days_saved'].to_numpy(float)
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-10, equal_nan=True)
        finite = np.isfinite(a)
        if finite.any():
            maximum_error_difference = max(maximum_error_difference, float(abs(a[finite] - b[finite]).max()))
        for suffix in ['_date_available', '_window_available']:
            np.testing.assert_array_equal(aligned[family + suffix + '_computed'], aligned[family + suffix + '_saved'])
    comparisons = []
    tables = {name: pd.read_csv(destination / (name + '.csv')) for name in
        ['day_overall', 'day_stages', 'day_en', 'day_contrasts', 'day_en_contrasts', 'model_comparisons']}
    tables = {name: table[table.family.isin(FAMILIES)].copy() if 'family' in table else table for name, table in tables.items()}

    def compare(table_name, keys, metric, value, observations, locations):
        table = tables[table_name]
        selected = np.ones(len(table), bool)
        for key, item in {**keys, 'metric': metric}.items():
            selected &= table[key].eq(item).to_numpy()
        row = table.loc[selected]
        assert len(row) == 1, (table_name, keys, metric)
        saved = row.iloc[0]
        np.testing.assert_allclose(value, saved.value, rtol=0, atol=1e-10, equal_nan=True)
        assert observations == saved.observations and locations == saved.locations
        comparisons.append(dict(table=table_name + '.csv', **keys, metric=metric,
            computed=float(value) if np.isfinite(value) else None,
            saved=float(saved.value) if np.isfinite(saved.value) else None,
            observations=int(observations), locations=int(locations)))
        return saved

    def compare_group(name, q, keys):
        common = q[q.common_finite]
        for family in FAMILIES:
            error = common[family + '_error_days'].to_numpy(float)
            for metric, values in [('mae_days', abs(error)), ('bias_days', error)]:
                compare(name, {**keys, 'family': family}, metric,
                    float(values.mean()) if len(values) else np.nan, len(common), common.weather_cell.nunique())
            compare(name, {**keys, 'family': family}, 'availability',
                float(np.isfinite(q[family + '_error_days']).mean()) if len(q) else np.nan,
                len(q), q.weather_cell.nunique())

    for protocol, frame in computed.groupby('protocol'):
        compare_group('day_overall', frame, dict(protocol=protocol))
        common_protocol = frame[frame.common_finite]
        reference = common_protocol['residual_MLP_error_days'].to_numpy(float)
        for family in FAMILIES:
            if family == 'residual_MLP':
                continue
            error = common_protocol[family + '_error_days'].to_numpy(float)
            for metric, differences in [('mae_days', abs(error) - abs(reference)),
                                         ('bias_days', error - reference)]:
                saved = compare('model_comparisons', dict(protocol=protocol, family=family,
                    baseline='residual_MLP'), metric,
                    float(differences.mean()) if len(differences) else np.nan,
                    len(common_protocol), common_protocol.weather_cell.nunique())
                assert saved.difference_is == 'model_minus_baseline'
        for index in range(len(STAGES)):
            compare_group('day_stages', frame[frame.stage_index.eq(index)],
                dict(protocol=protocol, stage_index=index))
        for zone, group in frame.groupby('en_zone'):
            compare_group('day_en', group, dict(protocol=protocol, en_zone=zone))
            common = group[group.common_finite]
            # Independently reconstruct regional model-minus-thermal means from
            # raw NPZ-derived errors, without using day_en or its contrast helper.
            for family in ['residual_RF', 'residual_MLP', 'thermal_transformer']:
                model_error = common[family + '_error_days'].to_numpy(float)
                for baseline_family in ['T', 'nonlinear_T']:
                    baseline_error = common[baseline_family + '_error_days'].to_numpy(float)
                    for metric in ['mae_days', 'bias_days']:
                        model_values = abs(model_error) if metric == 'mae_days' else model_error
                        baseline_values = abs(baseline_error) if metric == 'mae_days' else baseline_error
                        model_value = float(model_values.mean()) if len(common) else np.nan
                        baseline_value = float(baseline_values.mean()) if len(common) else np.nan
                        saved = compare('day_en_contrasts', dict(protocol=protocol, en_zone=zone,
                            family=family, baseline=baseline_family), metric,
                            model_value - baseline_value, len(common), common.weather_cell.nunique())
                        np.testing.assert_allclose([model_value, baseline_value],
                            [saved.model_value, saved.baseline_value], rtol=0, atol=1e-10, equal_nan=True)
                        assert saved.difference_is == 'model_minus_baseline'
    baseline = computed[computed.protocol.eq('random')]
    for protocol in sorted(set(computed.protocol) - {'random'}):
        target = computed[computed.protocol.eq(protocol)]
        match = baseline.merge(target, on='label_id', suffixes=('_random', '_target'), validate='one_to_one')
        q = match[match.common_finite_random & match.common_finite_target]
        np.testing.assert_array_equal(q.weather_cell_random, q.weather_cell_target)
        for family in FAMILIES:
            first, second = q[family + '_error_days_random'], q[family + '_error_days_target']
            for metric, difference in [('mae_days', abs(second) - abs(first)), ('bias_days', second - first)]:
                compare('day_contrasts', dict(protocol=protocol, family=family,
                    contrast=protocol + '_minus_random'), metric, float(difference.mean()),
                    len(q), q.weather_cell_random.nunique())
    for name, table in tables.items():
        assert len([record for record in comparisons if record['table'] == name + '.csv']) == len(table)
    result = dict(complete=True, version=VERSION, independent_of_analysis_aggregation=True,
        independent_of_day_interval_helper=True, cases=len(experiment_design(base)), comparisons=len(comparisons),
        prediction_rows=len(computed), raw_error_values_checked=len(computed) * len(FAMILIES),
        maximum_absolute_day_error_difference=maximum_error_difference,
        interval_checks='Point estimates and raw prediction errors; bootstrap intervals checked by focused bootstrap tests',
        records=comparisons, input_sha256=input_hashes,
        analysis_summary_sha256=sha(destination / 'summary.json'),
        checked_output_sha256={path.name: sha(path) for path in
            [destination / (name + '.csv') for name in tables] + [wide_path]})
    dump(destination / 'independent_metric_verification.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=BASE)
    parser.add_argument('--sample', type=int, default=32)
    parser.add_argument('--report-dir', type=Path)
    parser.add_argument('--partial', action='store_true')
    parser.add_argument('--metrics-only', action='store_true')
    args = parser.parse_args()
    independent_metrics(args.output) if args.metrics_only else verify(args.output, args.sample, args.partial, args.report_dir)
