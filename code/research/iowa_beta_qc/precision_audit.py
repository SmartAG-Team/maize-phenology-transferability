"""Additive source/precision audit of the existing frozen six-family hindcasts.

DWD onset residuals and C2D2 stage-interval distances are different outcomes.
Equal-record source estimates describe each observed cohort; they do not make
those outcomes interchangeable or identify effects of observational precision.
"""

from data_paths import release_directory

from data_paths import dataset_file
from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd

from . import STAGES, VERSION
from .data import BASE, sha
from .day_metrics import clustered_estimates, SEED
from model.common.schema import FAMILIES

PROTOCOLS = ('spatial', 'temporal_2011', 'temporal_2016')
ERROR_COLUMNS = [family + '_error_days' for family in FAMILIES]
IDENTITY_COLUMNS = ['source', 'unit', 'u', 'weather_cell', 'country', 'en_zone',
    'stage_index', 'stage', 'elapsed_days']


def enrich_predictions(predictions, labels):
    """Attach source precision only after validating exact label provenance."""
    if not labels.label_id.is_unique or predictions.duplicated(['protocol', 'label_id']).any():
        raise ValueError('Repeated label identity in release labels or protocol predictions')
    if not predictions.source.isin(['DWD', 'C2D2']).all():
        raise ValueError('Unknown source in predictions')
    if predictions.common_finite.isna().any() or not predictions.common_finite.isin([True, False]).all():
        raise ValueError('common_finite must contain explicit Boolean flags')
    finite = np.isfinite(predictions[ERROR_COLUMNS].to_numpy(float)).all(axis=1)
    if not np.array_equal(predictions.common_finite.to_numpy(bool), finite):
        raise ValueError('common_finite differs from finite errors under all five models')
    extra = ['statistic', 'conversion_flag', 'monotonic_adjusted', 'record_group', 'site', 'site_year']
    required = ['label_id', *IDENTITY_COLUMNS, *extra]
    missing = set(required) - set(labels)
    if missing:
        raise ValueError('Labels lack precision provenance: ' + ', '.join(sorted(missing)))
    merged = predictions.merge(labels[required], on='label_id', how='left',
        suffixes=('', '_label'), validate='many_to_one', indicator=True, sort=False)
    if not merged._merge.eq('both').all():
        raise ValueError('Prediction label absent from release labels')
    for column in IDENTITY_COLUMNS:
        actual, expected = merged[column], merged[column + '_label']
        if not actual.eq(expected).all():
            raise ValueError('Prediction/label provenance differs: ' + column)
    for column in ['conversion_flag', 'monotonic_adjusted']:
        if merged[column].isna().any() or not merged[column].isin([True, False]).all():
            raise ValueError('Non-Boolean precision flag: ' + column)
    return merged.drop(columns=['_merge', *[column + '_label' for column in IDENTITY_COLUMNS]])


def source_statistics(frame, replicates=2000):
    """Estimate source scores and paired MLP-minus-Beta changes in one draw set."""
    scores, comparisons = [], []
    for (protocol, source), group in frame.groupby(['protocol', 'source'], sort=True):
        common = group.loc[group.common_finite]
        error = common[ERROR_COLUMNS].to_numpy(float)
        beta = error[:, FAMILIES.index('nonlinear_T')]
        mlp = error[:, FAMILIES.index('residual_MLP')]
        values = np.c_[abs(error), error, abs(mlp) - abs(beta), mlp - beta]
        estimates = clustered_estimates(common, values, replicates=replicates, seed=SEED)
        for i, metric in enumerate(['mae_days', 'bias_days']):
            for j, family in enumerate(FAMILIES):
                scores.append(dict(protocol=protocol, source=source, family=family, metric=metric,
                    outcome='onset residual' if source == 'DWD' else 'signed stage-interval distance',
                    unit='days', **estimates[i * len(FAMILIES) + j]))
            comparisons.append(dict(protocol=protocol, source=source, family='residual_MLP',
                baseline='nonlinear_T', metric=metric, difference_is='MLP minus Beta thermal',
                unit='days', **estimates[2 * len(FAMILIES) + i]))
    return pd.DataFrame(scores), pd.DataFrame(comparisons)


def zero_error_statistics(frame):
    """All common-finite C2D2 visits, including terminal and censored intervals."""
    rows = []
    visits = frame[frame.source.eq('C2D2') & frame.common_finite]
    for protocol, group in visits.groupby('protocol', sort=True):
        for family in FAMILIES:
            count = int(group[family + '_error_days'].eq(0.).sum())
            rows.append(dict(protocol=protocol, family=family, source='C2D2',
                observations=len(group), locations=group.weather_cell.nunique(),
                terminal_observations=int(group.stage_index.eq(len(STAGES) - 1).sum()),
                zero_error_observations=count, zero_error_fraction=count / len(group),
                denominator='All common-finite C2D2 visits, including R6 and censored upper boundaries',
                interpretation='Zero distance is interval compatibility, not exact onset or stage classification'))
    return pd.DataFrame(rows)


def reporting_statistics(frame):
    """Descriptive provider-statistic scores; no small-group bootstrap claims."""
    rows = []
    visits = frame[frame.source.eq('C2D2') & frame.common_finite]
    for (protocol, statistic), group in visits.groupby(['protocol', 'statistic'], sort=True, dropna=False):
        for family in FAMILIES:
            error = group[family + '_error_days'].to_numpy(float)
            for metric, value in [('mae_days', abs(error).mean()), ('bias_days', error.mean())]:
                rows.append(dict(protocol=protocol, source='C2D2', statistic=statistic,
                    family=family, metric=metric, value=float(value), unit='days',
                    observations=len(group), locations=group.weather_cell.nunique(),
                    planting_sequences=group.unit.nunique(), low=None, high=None,
                    uncertainty='Descriptive subgroup only; no bootstrap interval'))
    return pd.DataFrame(rows)


def finite_width_records(visits, archive):
    """Finite occupied-stage widths, aligned by archived unit and visit stage."""
    if not visits.source.eq('C2D2').all() or not visits.common_finite.all():
        raise ValueError('Widths require common-finite C2D2 visits')
    if tuple(archive['stage_order']) != STAGES:
        raise ValueError('Archived stage order differs')
    lookup = pd.Index(archive['u'])
    if not lookup.is_unique:
        raise ValueError('Archived schedule units must be unique')
    at = lookup.get_indexer(visits.u)
    if np.any(at < 0):
        raise ValueError('C2D2 visit unit absent from archived schedules')
    stage = visits.stage_index.to_numpy(int)
    if np.any((stage < 0) | (stage >= len(STAGES))):
        raise ValueError('Visit stage outside retained stage order')
    result = visits[['label_id', 'protocol', 'case', 'u', 'unit', 'weather_cell',
        'source', 'stage_index', 'common_finite']].copy().reset_index(drop=True)
    result['terminal'] = stage == len(STAGES) - 1
    for family in FAMILIES:
        schedule = np.asarray(archive[family], float)
        if schedule.shape != (len(lookup), len(STAGES)):
            raise ValueError('Archived schedule shape differs: ' + family)
        lower = schedule[at, stage]
        upper = schedule[at, np.minimum(stage + 1, len(STAGES) - 1)]
        finite = np.isfinite(lower) & np.isfinite(upper) & ~result.terminal.to_numpy()
        if np.any(finite & (upper < lower)):
            raise ValueError('Reversed occupied-stage interval: ' + family)
        result[family + '_width_days'] = np.where(finite, upper - lower, np.nan)
    result['common_finite_width'] = np.isfinite(result[[family + '_width_days'
        for family in FAMILIES]].to_numpy(float)).all(axis=1) & ~result.terminal
    return result


def width_statistics(records):
    """Compare widths on identical nonterminal visit IDs under all five models."""
    rows = []
    for protocol, group in records.groupby('protocol', sort=True):
        terminal = int(group.terminal.sum())
        common = group[group.common_finite_width]
        for family in FAMILIES:
            values = common[family + '_width_days'].to_numpy(float)
            available = int(group[family + '_width_days'].notna().sum())
            rows.append(dict(protocol=protocol, source='C2D2', family=family, unit='days',
                common_finite_visit_observations=len(group), terminal_excluded_observations=terminal,
                nonterminal_visit_observations=len(group) - terminal,
                model_finite_width_observations=available,
                model_missing_boundary_observations=len(group) - terminal - available,
                common_finite_width_observations=len(common), common_width_locations=common.weather_cell.nunique(),
                common_width_planting_sequences=common.unit.nunique(),
                median_width_days=float(np.median(values)) if len(values) else None,
                p25_width_days=float(np.quantile(values, .25)) if len(values) else None,
                p75_width_days=float(np.quantile(values, .75)) if len(values) else None,
                denominator='Identical nonterminal C2D2 visit IDs with finite occupied intervals under all five models',
                excludes='Terminal R6; missing next-stage or lower boundary; censored/nonfinite upper boundary'))
    return pd.DataFrame(rows)


def _counts(group):
    return dict(observations=len(group), weather_cells=group.weather_cell.nunique(),
        planting_sequences=group.unit.nunique(), sites=group.site.nunique(),
        site_years=group.site_year.nunique(), original_C2D2_trial_groups=group.record_group.nunique(),
        countries=group.country.nunique(), environmental_zones=group.en_zone.nunique())


def _coverage(labels, frame, dimension):
    rows = []
    cohorts = [('release', 'all', labels)]
    for protocol, group in frame.groupby('protocol', sort=True):
        cohorts.extend([(protocol, 'all_test', group),
            (protocol, 'common_finite', group.loc[group.common_finite])])
    for protocol, support, cohort in cohorts:
        for (source, value), group in cohort.groupby(['source', dimension], sort=True, dropna=False):
            rows.append(dict(protocol=protocol, support=support, source=source,
                **{dimension: value}, **_counts(group)))
    return pd.DataFrame(rows)


def _conversion_audit(labels):
    rows = []
    for (source, stage, index), group in labels.groupby(['source', 'stage', 'stage_index'], sort=True):
        rows.append(dict(source=source, stage=stage, stage_index=int(index), observations=len(group),
            conversion_flag_true=int(group.conversion_flag.eq(True).sum()),
            conversion_flag_false=int(group.conversion_flag.eq(False).sum()),
            conversion_flag_missing=int(group.conversion_flag.isna().sum()),
            monotonic_adjusted_true=int(group.monotonic_adjusted.eq(True).sum()),
            monotonic_adjusted_false=int(group.monotonic_adjusted.eq(False).sum()),
            monotonic_adjusted_missing=int(group.monotonic_adjusted.isna().sum())))
    return pd.DataFrame(rows)


def run(base=BASE, replicates=2000):
    """Write precision_* outputs only; fitted models and prior analysis stay frozen."""
    base = release_directory(base)
    if not isinstance(replicates, int) or replicates < 0:
        raise ValueError('Bootstrap replicates must be a nonnegative integer')
    destination = base / 'analysis'
    input_paths = [destination / 'day_predictions.csv.gz', (dataset_file(base, 'labels.csv.gz')),
        (dataset_file(base, 'units.csv.gz')), (dataset_file(base, 'manifest.json'))]
    labels = pd.read_csv(input_paths[1], low_memory=False)
    units = pd.read_csv(input_paths[2], low_memory=False)
    predictions = pd.read_csv(input_paths[0], low_memory=False)
    predictions = predictions[predictions.protocol.isin(PROTOCOLS)].copy()
    if set(predictions.protocol) != set(PROTOCOLS):
        raise ValueError('Audit requires spatial and both declared temporal protocols')
    frame = enrich_predictions(predictions, labels)
    scores, paired = source_statistics(frame, replicates)
    cohort_rows = []
    for (protocol, source), group in frame.groupby(['protocol', 'source'], sort=True):
        for support, cohort in [('all_test', group), ('common_finite', group.loc[group.common_finite])]:
            cohort_rows.append(dict(protocol=protocol, source=source, support=support, **_counts(cohort),
                non_common_finite_observations=int((~group.common_finite).sum())))
    width_parts, fitting_rows = [], []
    common_visits = frame[frame.source.eq('C2D2') & frame.common_finite]
    for case, group in frame.groupby('case', sort=True):
        folder = base / 'fits' / case
        if folder.parent != base / 'fits':
            raise ValueError('Invalid archived case name')
        archive_path = folder / 'stage_schedules.npz'
        complete_path, fitted_path = folder / 'complete.json', folder / 'fit_receipt.json'
        receipt = json.loads(complete_path.read_text())
        if not receipt.get('complete') or sha(archive_path) != receipt.get('files', {}).get('stage_schedules.npz'):
            raise ValueError('Archived schedule provenance differs: ' + case)
        fitted = json.loads(fitted_path.read_text())
        if not fitted.get('complete') or sha(fitted_path) != receipt.get('files', {}).get('fit_receipt.json'):
            raise ValueError('Frozen fitting receipt provenance differs: ' + case)
        fitting = fitted['fitting']
        beta = fitting['selected']['nonlinear_T']
        fitting_rows.append(dict(case=case, protocol=group.protocol.iloc[0],
            beta_response=beta['response'], beta_curvature=beta['curvature'],
            residual_baseline_family=fitting['residual_baseline_family'],
            residual_baseline_curvature=fitting['residual_baseline_curvature']))
        input_paths.extend([archive_path, complete_path, fitted_path])
        visits = common_visits[common_visits.case.eq(case)]
        with np.load(archive_path, allow_pickle=False) as archive:
            width_parts.append(finite_width_records(visits, archive))
    widths = pd.concat(width_parts, ignore_index=True)
    if widths.duplicated(['protocol', 'label_id']).any():
        raise ValueError('Duplicate C2D2 visit in finite width audit')
    conversion = _conversion_audit(labels)
    outputs = {
        'precision_source_scores.csv': scores,
        'precision_mlp_minus_beta.csv': paired,
        'precision_source_cohorts.csv': pd.DataFrame(cohort_rows),
        'precision_zero_errors.csv': zero_error_statistics(frame),
        'precision_reporting_statistics.csv': reporting_statistics(frame),
        'precision_interval_widths.csv': width_statistics(widths),
        'precision_width_support.csv.gz': widths,
        'precision_country_coverage.csv': _coverage(labels, frame, 'country'),
        'precision_zone_coverage.csv': _coverage(labels, frame, 'en_zone'),
        'precision_conversion_flags.csv': conversion,
        'precision_fitted_baselines.csv': pd.DataFrame(fitting_rows),
    }
    for name, table in outputs.items():
        table.to_csv(destination / name, index=False,
            compression={'method': 'gzip', 'mtime': 0} if name.endswith('.gz') else None)
    source_counts = labels.source.value_counts().to_dict()
    dwd_countries = sorted(labels.loc[labels.source.eq('DWD'), 'country'].unique().tolist())
    source_composition = [dict(source=source, **_counts(group),
        fraction_records=len(group) / len(labels)) for source, group in labels.groupby('source')]
    common_source = [dict(protocol=protocol, source=source, **_counts(group))
        for (protocol, source), group in frame[frame.common_finite].groupby(['protocol', 'source'])]
    input_hashes = {str(path): sha(path) for path in input_paths}
    input_hashes[str(Path(__file__))] = sha(__file__)
    summary = dict(complete=True, version=VERSION, protocols=list(PROTOCOLS),
        input_sha256=input_hashes, outputs={name: sha(destination / name) for name in outputs},
        source_counts=source_counts, source_composition=source_composition,
        common_finite_source_cohorts=common_source,
        release_observations=len(labels), release_weather_cells=labels.weather_cell.nunique(),
        release_planting_sequences=labels.unit.nunique(),
        release_connected_location_year_groups=units.random_group.nunique(),
        germany_observations=int(labels.country.eq('DE').sum()),
        germany_record_fraction=float(labels.country.eq('DE').mean()),
        dwd_countries=dwd_countries, dwd_germany_only=dwd_countries == ['DE'],
        represented_stages=sorted(labels.stage.unique().tolist()),
        all_17_stages_represented=set(labels.stage) == set(STAGES),
        conversion_flags=dict(observations=len(labels),
            all_true=bool(labels.conversion_flag.eq(True).all()),
            true=int(labels.conversion_flag.eq(True).sum()), false=int(labels.conversion_flag.eq(False).sum()),
            missing=int(labels.conversion_flag.isna().sum())),
        monotonic_adjustment=dict(any_true=bool(labels.monotonic_adjusted.eq(True).any()),
            true=int(labels.monotonic_adjusted.eq(True).sum()), false=int(labels.monotonic_adjusted.eq(False).sum()),
            missing=int(labels.monotonic_adjusted.isna().sum())),
        bootstrap=dict(replicates=replicates, seed=SEED, confidence_level=.95,
            method='Percentile whole-weather-cell resampling with replacement',
            estimand='Equal-record mean within each protocol/source common-finite cohort',
            physical_resampling_groups='Unique weather cells; all within-cell years, stages and records stay together',
            common_draws='All five models, both metrics and both MLP-minus-Beta contrasts use identical draws within each source/protocol',
            minimum_reported_points=1, minimum_reported_weather_cells=1,
            minimum_source_cohort_observations=min(row['observations'] for row in common_source),
            minimum_source_cohort_weather_cells=min(row['weather_cells'] for row in common_source),
            one_cell_interval='Degenerate; cannot quantify between-location uncertainty',
            conditioning='Fixed fitted model, selected hyperparameters, stage conversion and observed source cohort; no refitting or conversion uncertainty'),
        zero_fraction_denominator='All common-finite C2D2 visits, including R6 and censored upper boundaries',
        width_denominator='Identical nonterminal common-finite C2D2 visits with finite next-stage boundaries under all five models',
        width_availability='Model-specific finite-width counts retained separately; medians always share visit IDs',
        reporting_statistics='Equal-record descriptive subgroup scores; no bootstrap intervals',
        fitted_beta_curvatures=sorted({row['beta_curvature'] for row in fitting_rows}),
        scientific_scope='DWD onset residuals and C2D2 stage-interval distances are not interchangeable errors. '
            'Zero interval distance is compatibility, not onset accuracy. Source differences combine country, stage, period, '
            'reporting statistic and observational precision; they do not isolate a precision effect. '
            'The German-heavy release and Germany-only DWD support limit geographic generalization. '
            'Existing selected Beta baseline is the comparator; richer physiological baselines require a separate model experiment.',
        model_training_performed=False, prior_analysis_modified=False)
    (destination / 'precision_summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, default=BASE)
    parser.add_argument('--replicates', type=int, default=2000)
    args = parser.parse_args()
    summary = run(args.base, args.replicates)
    print(json.dumps(dict(complete=summary['complete'], source_counts=summary['source_counts'],
        germany_record_fraction=summary['germany_record_fraction'],
        bootstrap_replicates=summary['bootstrap']['replicates'], outputs=list(summary['outputs']))))


if __name__ == '__main__':
    main()
