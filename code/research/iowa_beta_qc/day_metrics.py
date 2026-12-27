"""Frozen-test temporal errors in days for onset and stage-at-visit labels.

``day_predictions.csv.gz`` has one row per protocol/label_id. It retains source,
case and weather-cell provenance, ``common_finite`` (finite errors for all five
families), and ``<family>_error_days``, ``<family>_date_available`` and
``<family>_window_available``. Primary errors pool both sources on that support.
Onset observations use predicted minus observed days. Visit observations use the
signed distance to the closed predicted stage interval. Zero includes boundary
ties and therefore does not mean exact categorical classification. An unresolved
lower boundary is missing, never an invented onset or an arbitrary penalty.
"""

from data_paths import release_directory

from data_paths import dataset_file

from pathlib import Path

import argparse

from dataclasses import asdict

from concurrent.futures import ThreadPoolExecutor

import json

import numpy as np

import pandas as pd

from . import STAGES, VERSION

from .data import BASE, ROOT, sha

from simulation.calibration import FAMILIES

from simulation.runner import design, experiment_design, dump

SEED = 17029

WINDOW = (0., 366.)

from simulation.common.metrics import stage_interval_error

def clustered_estimates(frame, values, replicates=2000, seed=SEED):
    """Equal-observation estimates and percentile whole-weather-cell intervals.

    Every column uses identical finite observations and bootstrap cluster draws.
    Columns can include paired differences; location resampling retains all
    within-location years, stages and source observations together.
    """
    values = np.asarray(values, float)
    if values.ndim == 1:
        values = values[:, None]
    if len(frame) != len(values) or np.any(~np.isfinite(values)):
        raise ValueError('Aligned common-finite observations are required')
    if not len(frame):
        return [dict(value=None, low=None, high=None, observations=0, locations=0)
                for _ in range(values.shape[1])]
    codes, cells = pd.factorize(frame.weather_cell, sort=True)
    count = np.bincount(codes).astype(float)
    sums = np.zeros((len(cells), values.shape[1]), float)
    np.add.at(sums, codes, values)
    point = sums.sum(0) / count.sum()
    intervals = np.full((2, values.shape[1]), np.nan)
    if replicates:
        rng = np.random.default_rng(seed)
        draws = []
        probability = np.full(len(cells), 1. / len(cells))
        for start in range(0, replicates, 100):
            frequency = rng.multinomial(len(cells), probability,
                size=min(100, replicates - start)).astype(float)
            draws.append((frequency @ sums) / (frequency @ count)[:, None])
        intervals = np.quantile(np.concatenate(draws), [.025, .975], axis=0)
    return [dict(value=float(point[j]), low=float(intervals[0, j]) if replicates else None,
        high=float(intervals[1, j]) if replicates else None, observations=len(frame),
        locations=len(cells)) for j in range(values.shape[1])]

def _scores(frame, replicates, **keys):
    common = frame.loc[frame.common_finite]
    errors = common[[family + '_error_days' for family in FAMILIES]].to_numpy(float)
    values = np.concatenate([abs(errors), errors], axis=1)
    estimates = clustered_estimates(common, values, replicates)
    rows = []
    for i, metric in enumerate(['mae_days', 'bias_days']):
        for j, family in enumerate(FAMILIES):
            rows.append(dict(**keys, family=family, metric=metric,
                **estimates[i * len(FAMILIES) + j]))
    for family in FAMILIES:
        rows.append(dict(**keys, family=family, metric='availability',
            value=float(frame[family + '_error_days'].notna().mean()) if len(frame) else None,
            low=None, high=None, observations=len(frame), locations=frame.weather_cell.nunique()))
    return rows

def _diagnostics(frame, case):
    rows = []
    for source, q in frame.groupby('source', sort=True):
        for family in FAMILIES:
            available = q[family + '_error_days'].notna()
            rows.append(dict(protocol=q.protocol.iloc[0], case=case, source=source, family=family,
                observations=len(q), locations=q.weather_cell.nunique(),
                date_available=int(q[family + '_date_available'].sum()),
                window_available=int(q[family + '_window_available'].sum()),
                error_available=int(available.sum()), common_finite=int(q.common_finite.sum()),
                availability=float(available.mean()),
                zero_error_observations=int(q[family + '_error_days'].eq(0).sum()),
                represented_stages=int(q.loc[available, 'stage_index'].nunique()),
                vegetative_observations=int((available & q.stage_index.le(9)).sum()),
                tasseling_observations=int((available & q.stage_index.eq(10)).sum()),
                reproductive_observations=int((available & q.stage_index.ge(11)).sum())))
    return rows

def load_predictions(base=BASE):
    """Read the declared corrected-release fits without changing frozen files.

    All fitted artifacts listed in each completion receipt are checked, including
    the fitted bundle and fit receipt. Analysis never opens model pickles.
    """
    base = release_directory(base)
    manifest_path = (dataset_file(base, 'manifest.json'))
    manifest_hash = sha(manifest_path)
    frames, inputs, diagnostics, cases, schedules = [], {str(manifest_path): manifest_hash}, [], [], []
    declared_cases = experiment_design(base, default=design)
    for case in declared_cases:
        folder = release_directory(base) / 'fits' / case.name
        receipt_path = folder / 'complete.json'
        receipt = json.loads(receipt_path.read_text())
        if not receipt.get('complete'):
            raise ValueError('Incomplete frozen fit: ' + case.name)
        signature = receipt.get('signature', {})
        if signature.get('version') != VERSION:
            raise ValueError('Frozen fit belongs to a different release: ' + case.name)
        if signature.get('dataset_manifest_sha256') != manifest_hash:
            raise ValueError('Frozen fit dataset manifest differs: ' + case.name)
        if signature.get('case') != asdict(case) or receipt.get('case') != asdict(case):
            raise ValueError('Frozen fit case metadata differs: ' + case.name)
        source_keys = {'code/research/iowa_beta_qc/learning.py', 'simulation/calibration.py'}
        if not source_keys.intersection(signature.get('code_sha256', {})):
            raise ValueError('Frozen fit lacks corrected-namespace learning provenance: ' + case.name)
        required_files = {'predictions.csv.gz', 'stage_schedules.npz', 'bundle.pkl', 'fit_receipt.json',
            'memberships.csv.gz'}
        if not required_files.issubset(receipt.get('files', {})):
            raise ValueError('Frozen fit lacks required fitted artifact checksums: ' + case.name)
        for name, recorded_digest in receipt['files'].items():
            digest = sha(folder / name)
            if digest != recorded_digest:
                raise ValueError('Frozen artifact checksum differs: ' + str(folder / name))
            inputs[str(folder / name)] = digest
        fitted = json.loads((folder / 'fit_receipt.json').read_text())
        if (not fitted.get('complete') or fitted.get('signature') != signature
                or fitted.get('bundle_sha256') != receipt['files']['bundle.pkl']):
            raise ValueError('Fitted bundle provenance differs from completion receipt: ' + case.name)
        inputs[str(receipt_path)] = sha(receipt_path)
        cases.append(dict(case=case.name, **asdict(case), complete_sha256=sha(receipt_path),
            **{key: receipt[key] for key in ['train_units', 'validation_units', 'test_units',
                'excluded_units', 'test_observations', 'seconds']}))
        original = pd.read_csv(folder / 'predictions.csv.gz', low_memory=False)
        if len(original) != receipt['test_observations'] or not original.label_id.is_unique:
            raise ValueError('Frozen test observation count or identity differs: ' + case.name)
        for column, value in [('case', case.name), ('protocol', case.protocol),
                ('joint_weight', case.joint_weight), ('fold', case.fold), ('cutoff', case.cutoff)]:
            if not original[column].eq(value).all():
                raise ValueError('Frozen prediction metadata differs: ' + column)
        columns = ['label_id', 'unit', 'u', 'source', 'weather_cell', 'year', 'country',
            'stage', 'stage_index', 'elapsed_days', 'case', 'fold', 'cutoff']
        frame = original[columns].copy()
        frame['protocol'] = case.protocol + (f'_{case.cutoff}' if case.cutoff else '')
        stages, days = frame.stage_index.to_numpy(int), frame.elapsed_days.to_numpy(float)
        is_visit = frame.source.eq('C2D2').to_numpy()
        if not frame.source.isin(['DWD', 'C2D2']).all():
            raise ValueError('Unknown observation source')
        with np.load(folder / 'stage_schedules.npz') as archived:
            if tuple(archived['stage_order']) != STAGES:
                raise ValueError('Archived stage order differs')
            lookup = pd.Index(archived['u'])
            if not lookup.is_unique or len(lookup) != receipt['test_units']:
                raise ValueError('Archived unit count or identity differs: ' + case.name)
            at = lookup.get_indexer(frame.u)
            if np.any(at < 0):
                raise ValueError('Observation unit absent from archived schedule')
            for family in FAMILIES:
                archived_schedule = archived[family]
                if archived_schedule.shape != (len(lookup), len(STAGES)):
                    raise ValueError('Archived schedule shape differs: ' + family)
                gaps = np.diff(archived_schedule, axis=1)
                finite_pairs = np.isfinite(gaps)
                collapsed = finite_pairs & (gaps <= 1e-6)
                reversed_pairs = finite_pairs & (gaps < -1e-6)
                if reversed_pairs.any():
                    raise ValueError('Archived stage schedule reverses order: ' + family)
                schedules.append(dict(case=case.name, **asdict(case), family=family,
                    target_units=len(archived_schedule),
                    all_stages_available=int(np.isfinite(archived_schedule).all(1).sum()),
                    adjacent_finite_pairs=int(finite_pairs.sum()),
                    coincident_adjacent_arrivals=int(collapsed.sum()),
                    units_with_coincident_arrivals=int(collapsed.any(1).sum()),
                    reversed_adjacent_arrivals=int(reversed_pairs.sum())))
                schedule = archived_schedule[at]
                lower = schedule[np.arange(len(frame)), stages]
                # CSV stores float32 schedules with their short decimal repr;
                # use the full archived schedule after checking that roundtrip.
                np.testing.assert_allclose(lower, original[family + '_date'], rtol=1e-7,
                    atol=2e-5, equal_nan=True)
                error = lower - days
                visit_error = stage_interval_error(schedule, stages, days)
                error[is_visit] = visit_error[is_visit]
                frame[family + '_error_days'] = error
                frame[family + '_date_available'] = np.isfinite(lower)
                frame[family + '_window_available'] = np.where(is_visit,
                    np.isfinite(visit_error), np.isfinite(error))
                exact = is_visit & original[family + '_stage'].eq(frame.stage_index).to_numpy()
                if np.any(exact & (np.abs(error) > 1e-9)):
                    raise ValueError('Exact categorical stage agreement has nonzero temporal error')
        frame['common_finite'] = np.isfinite(frame[[f + '_error_days' for f in FAMILIES]]).all(axis=1)
        diagnostics.extend(_diagnostics(frame, case.name))
        frames.append(frame)
    predictions = pd.concat(frames, ignore_index=True)
    if predictions.duplicated(['protocol', 'label_id']).any():
        raise ValueError('Repeated protocol/label observation')
    labels_path = (dataset_file(base, 'labels.csv.gz'))
    labels = pd.read_csv(labels_path, usecols=['label_id'])
    if not labels.label_id.is_unique:
        raise ValueError('Release label identifiers must be unique')
    for protocol in sorted(predictions.protocol.unique()):
        if protocol in ['random', 'spatial']:
            if set(predictions.loc[predictions.protocol.eq(protocol), 'label_id']) != set(labels.label_id):
                raise ValueError('Pooled folds do not cover every release label: ' + protocol)
    inputs[str(labels_path)] = sha(labels_path)
    return predictions, inputs, diagnostics, pd.DataFrame(cases), pd.DataFrame(schedules)

def paired_contrasts(predictions, replicates=2000):
    """Spatial/temporal minus random on identical labels finite in all models."""
    rows = []
    baseline = predictions[predictions.protocol.eq('random')]
    for protocol in sorted(set(predictions.protocol) - {'random'}):
        target = predictions[predictions.protocol.eq(protocol)]
        merged = baseline.merge(target, on='label_id', suffixes=('_random', '_target'),
            validate='one_to_one')
        common = merged.common_finite_random & merged.common_finite_target
        q = merged.loc[common]
        for column in ['weather_cell', 'stage_index', 'source', 'elapsed_days']:
            if not q[column + '_random'].equals(q[column + '_target']):
                raise ValueError('Paired observation metadata differs: ' + column)
        first = q[[f + '_error_days_random' for f in FAMILIES]].to_numpy(float)
        second = q[[f + '_error_days_target' for f in FAMILIES]].to_numpy(float)
        differences = np.concatenate([abs(second) - abs(first), second - first], axis=1)
        estimates = clustered_estimates(q.rename(columns={'weather_cell_random': 'weather_cell'}),
            differences, replicates)
        for i, metric in enumerate(['mae_days', 'bias_days']):
            for j, family in enumerate(FAMILIES):
                rows.append(dict(contrast=protocol + '_minus_random', protocol=protocol,
                    family=family, metric=metric, difference_is='target minus random',
                    **estimates[i * len(FAMILIES) + j]))
    return pd.DataFrame(rows)

def model_comparisons(predictions, replicates=2000):
    """Paired family-minus-MLP errors on identical observations and cell draws."""
    rows = []
    baseline = 'residual_MLP'
    families = [family for family in FAMILIES if family != baseline]
    for protocol, frame in predictions.groupby('protocol', sort=True):
        common = frame.loc[frame.common_finite]
        reference = common[baseline + '_error_days'].to_numpy(float)
        errors = common[[family + '_error_days' for family in families]].to_numpy(float)
        values = np.concatenate([abs(errors) - abs(reference[:, None]),
                                 errors - reference[:, None]], axis=1)
        estimates = clustered_estimates(common, values, replicates)
        for i, metric in enumerate(['mae_days', 'bias_days']):
            for j, family in enumerate(families):
                rows.append(dict(protocol=protocol, family=family, baseline=baseline,
                    metric=metric, difference_is='model_minus_baseline',
                    **estimates[i * len(families) + j]))
    return pd.DataFrame(rows)

def load_en_mapping(base=BASE):
    """Use the release-local EN mapping, falling back only when it is absent."""
    base = release_directory(base)
    local = (dataset_file(base, 'en_reference_cells.csv'))
    mapping_path = local if local.exists() else ROOT / 'data/other/environmental_zones/reference_cell_en_zones.csv'
    mapping = pd.read_csv(mapping_path, keep_default_na=False)
    cells_path = (dataset_file(base, 'reference_cells.csv'))
    cells = pd.read_csv(cells_path)
    if not mapping.weather_cell.is_unique or set(mapping.weather_cell) != set(cells.weather_cell):
        raise ValueError('EN mapping must cover every release reference weather cell exactly once')
    if not mapping.en_zone_status.eq('assigned').all() or mapping.en_zone.eq('').any():
        raise ValueError('Every release reference cell requires a published EN assignment')
    return mapping, cells, mapping_path, cells_path

def _protocol_scores(task):
    """Independent protocol summaries; every bootstrap retains its fixed seed."""
    protocol, frame, replicates = task
    overall = _scores(frame, replicates, protocol=protocol)
    stages, zones = [], []
    for index, stage in enumerate(STAGES):
        stages.extend(_scores(frame[frame.stage_index.eq(index)], replicates // 2,
            protocol=protocol, stage=stage, stage_index=index))
    for zone, group in frame.groupby('en_zone', sort=True):
        zones.extend(_scores(group, 0, protocol=protocol, en_zone=zone))
    return overall, stages, zones, _diagnostics(frame, 'pooled_protocol')

def run(base=BASE, replicates=2000):
    """Append reproducible day-metric artifacts; never refit or alter old outputs."""
    base = release_directory(base)
    destination = base / 'analysis'
    destination.mkdir(parents=True, exist_ok=True)
    if replicates < 0:
        raise ValueError('Bootstrap replicate count must be nonnegative')
    predictions, inputs, diagnostics, cases, schedule_diagnostics = load_predictions(base)
    mapping, cells, mapping_path, cells_path = load_en_mapping(base)
    inputs[str(mapping_path)], inputs[str(cells_path)] = sha(mapping_path), sha(cells_path)
    predictions = predictions.merge(mapping[['weather_cell', 'en_zone']], on='weather_cell',
        validate='many_to_one', sort=False)
    if predictions.en_zone.isna().any():
        raise ValueError('Observation has no EN assignment')
    predictions['phase'] = np.select([predictions.stage_index.le(9), predictions.stage_index.eq(10)],
        ['vegetative', 'tasseling'], default='reproductive')
    overall, stages, en_rows = [], [], []
    stage_bootstrap = replicates // 2
    tasks = [(protocol, q, replicates) for protocol, q in predictions.groupby('protocol', sort=True)]
    with ThreadPoolExecutor(max_workers=min(4, len(tasks))) as executor:
        for protocol_overall, protocol_stages, protocol_zones, protocol_diagnostics in executor.map(_protocol_scores, tasks):
            overall.extend(protocol_overall)
            stages.extend(protocol_stages)
            en_rows.extend(protocol_zones)
            diagnostics.extend(protocol_diagnostics)
    labels = pd.read_csv((dataset_file(base, 'labels.csv.gz')),
        usecols=['label_id', 'weather_cell', 'source', 'u'])
    coverage = labels.merge(mapping[['weather_cell', 'en_zone', 'en_zone_status']],
        on='weather_cell', validate='many_to_one')
    if coverage.en_zone.isna().any():
        raise ValueError('Release labels lack an EN assignment')
    en_coverage = coverage.groupby(['source', 'en_zone', 'en_zone_status']).agg(
        observations=('label_id', 'size'), weather_cells=('weather_cell', 'nunique'),
        planting_sequences=('u', 'nunique')).reset_index()
    tables = dict(day_overall=pd.DataFrame(overall), day_stages=pd.DataFrame(stages),
        day_en=pd.DataFrame(en_rows), day_contrasts=paired_contrasts(predictions, replicates),
        model_comparisons=model_comparisons(predictions, replicates),
        day_diagnostics=pd.DataFrame(diagnostics), cases=cases,
        schedule_diagnostics=schedule_diagnostics, en_coverage=en_coverage)
    for name, table in tables.items():
        table.to_csv(destination / (name + '.csv'), index=False)
    predictions.to_csv(destination / 'day_predictions.csv.gz', index=False,
        compression={'method': 'gzip', 'mtime': 0})
    files = [destination / (name + '.csv') for name in tables] + [destination / 'day_predictions.csv.gz']
    summary = dict(version=VERSION, complete=True, completed_cases=len(cases),
        expected_cases=len(experiment_design(base, default=design)), missing_cases=[],
        input_sha256=inputs, output_sha256={p.name: sha(p) for p in files},
        implementation_sha256=sha(Path(__file__)), primary_joint_weight=.25,
        residual_baseline_family='nonlinear_T',
        residual_baseline_response='beta',
        protocols=sorted(predictions.protocol.unique()), families=list(FAMILIES),
        stages=list(STAGES), bootstrap_seed=SEED, overall_bootstrap=replicates,
        stage_bootstrap=stage_bootstrap, paired_bootstrap=replicates,
        model_comparison_bootstrap=replicates,
        reference_cells=len(cells), en_cells_assigned=len(mapping),
        prediction_rows=len(predictions), release_observations=len(labels),
        release_planting_sequences=labels.u.nunique(),
        en_mapping=str(mapping_path),
        methods=dict(dwd_error='Simulated stage arrival minus observed elapsed days',
            c2d2_error='Projection(observed elapsed days onto closed [t_stage,t_next]) minus observed days',
            sign='Positive: simulated stage occurs too late; negative: too early; zero: compatible interval',
            terminal='R6 upper boundary is positive infinity',
            right_censoring='Missing next arrival with finite current arrival: upper infinity only for days 0..366',
            unresolved_lower='NaN error; no invented onset date or arbitrary penalty',
            boundary_ties='Closed intervals give zero at adjacent-stage boundary ties; zero is minimum temporal inconsistency, not exact categorical classification',
            primary_support='Common finite errors across all five model families within each protocol; sources pooled',
            contrast_support='Exact label_id intersection; common finite across all five families and both protocols',
            model_comparison_support='Family minus MLP on common finite records; paired whole-weather-cell draws',
            weighting='Each observation equal weight; no stage macro averaging',
            confidence_intervals='2.5th and 97.5th percentiles of whole-weather-cell bootstrap; identical draws across families and metrics',
            en_strata='Published EN zones; point estimates on the primary common-finite subset in each zone',
            availability='Per-model finite temporal errors / all protocol observations; no imputation',
            interpretation='Pooled scores combine onset-date error and stage-interval inconsistency; the latter measures minimum required temporal adjustment, not unobserved onset error'),
        prediction_schema=dict(key=['protocol', 'label_id'], error_columns='<family>_error_days',
            availability_columns=['<family>_date_available', '<family>_window_available'],
            primary_selection='common_finite == True', provenance=['source', 'case', 'fold', 'cutoff', 'u', 'weather_cell'],
            units='days; availability is a proportion'))
    dump(destination / 'day_summary.json', summary)
    return summary

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=BASE)
    parser.add_argument('--bootstrap', '--replicates', dest='replicates', type=int, default=2000)
    args = parser.parse_args()
    result = run(args.output, args.replicates)
    print(json.dumps({key: result[key] for key in ['prediction_rows', 'reference_cells', 'overall_bootstrap']}))
