"""Source precision, exact shared support, and finite interval denominators."""

from data_paths import dataset_file, observation_directory

from simulation.provenance import verify_recorded_hash

import importlib

import numpy as np

import pandas as pd

import pytest

from research.iowa_beta_qc import STAGES

from simulation.calibration import FAMILIES

def small_cohort():
    labels = pd.DataFrame(dict(label_id=list('abcdef'), unit=list('ABCDEF'), u=range(6),
        source=['DWD'] * 4 + ['C2D2'] * 2,
        weather_cell=['x', 'x', 'y', 'z', 'p', 'q'], country=['DE'] * 4 + ['FR', 'ES'],
        en_zone=['CON'] * 4 + ['ATC', 'MDN'], stage_index=[0] * 6,
        stage=['VE'] * 6, elapsed_days=[10.] * 6,
        statistic=['unknown'] * 4 + ['maximum', 'replicate_mean'],
        conversion_flag=[True] * 6, monotonic_adjusted=[False] * 6,
        record_group=[np.nan] * 4 + [10., 11.], site=['d1', 'd1', 'd2', 'd3', 'c1', 'c2'],
        site_year=['d1|2020', 'd1|2020', 'd2|2020', 'd3|2020', 'c1|2020', 'c2|2020']))
    predicted = labels.drop(columns=['statistic', 'conversion_flag', 'monotonic_adjusted',
        'record_group', 'site', 'site_year']).assign(protocol='spatial', case='spatial_test',
        common_finite=[True, True, True, False, True, True])
    for family in FAMILIES:
        predicted[family + '_error_days'] = [-4., -4., -1., 1000., 0., 2.]
    predicted['residual_MLP_error_days'] = [-1., -1., 1., 1000., 0., -1.]
    predicted.loc[3, FAMILIES[-1] + '_error_days'] = np.nan
    return predicted, labels

def test_source_cohort_join_checks_identity_and_rejects_finite_flag_drift():
    audit = importlib.import_module('research.iowa_beta_qc.precision_audit')
    predicted, labels = small_cohort()
    result = audit.enrich_predictions(predicted, labels.iloc[::-1])
    assert result.label_id.tolist() == predicted.label_id.tolist()
    assert result.loc[result.label_id.eq('e'), 'statistic'].item() == 'maximum'
    wrong = labels.copy(); wrong.loc[0, 'source'] = 'C2D2'
    with pytest.raises(ValueError, match='source'):
        audit.enrich_predictions(predicted, wrong)
    wrong = predicted.copy(); wrong.loc[3, 'common_finite'] = True
    with pytest.raises(ValueError, match='common_finite'):
        audit.enrich_predictions(wrong, labels)

def test_source_scores_weight_records_and_pair_mlp_minus_beta_on_all_model_support():
    audit = importlib.import_module('research.iowa_beta_qc.precision_audit')
    predicted, labels = small_cohort()
    frame = audit.enrich_predictions(predicted, labels)
    scores, paired = audit.source_statistics(frame, replicates=400)
    dwd = scores[scores.source.eq('DWD')]
    beta = dwd[dwd.family.eq('nonlinear_T')].set_index('metric')
    mlp = dwd[dwd.family.eq('residual_MLP')].set_index('metric')
    assert beta.loc['mae_days', 'value'] == 3.
    assert mlp.loc['mae_days', 'value'] == 1.
    assert beta.loc['bias_days', 'value'] == -3.
    assert mlp.loc['bias_days', 'value'] == pytest.approx(-1 / 3)
    change = paired[paired.source.eq('DWD')].set_index('metric')
    assert change.loc['mae_days', 'value'] == -2.
    assert change.loc['bias_days', 'value'] == pytest.approx(8 / 3)
    assert change.observations.eq(3).all() and change.locations.eq(2).all()
    # These exact percentile bounds come from retaining all repeated rows in a
    # sampled cell; a row bootstrap or an independently subtracted CI differs.
    assert change.loc['mae_days', 'low'] == -3.
    assert change.loc['mae_days', 'high'] == 0.
    assert change.loc['bias_days', 'low'] == 2.
    assert change.loc['bias_days', 'high'] == 3.

def test_width_medians_share_finite_nonterminal_visits_and_keep_availability():
    audit = importlib.import_module('research.iowa_beta_qc.precision_audit')
    visits = pd.DataFrame(dict(label_id=list('abcd'), protocol='spatial', case='s',
        u=range(4), unit=list('ABCD'), weather_cell=['x', 'y', 'z', 'w'],
        stage_index=[0, 1, 16, 2], source='C2D2', common_finite=True))
    archive = dict(u=np.arange(4), stage_order=np.array(STAGES))
    for family in FAMILIES:
        archive[family] = np.tile(np.arange(17.) * 10, (4, 1))
    archive['T'][1, 2] = np.nan
    archive['residual_MLP'][0] = np.arange(17.) * 20
    archive['residual_MLP'][1] = np.arange(17.) * 100
    records = audit.finite_width_records(visits, archive)
    assert records.loc[records.common_finite_width, 'label_id'].tolist() == ['a', 'd']
    result = audit.width_statistics(records).set_index('family')
    assert result.common_finite_visit_observations.eq(4).all()
    assert result.terminal_excluded_observations.eq(1).all()
    assert result.common_finite_width_observations.eq(2).all()
    assert result.loc['T', 'model_finite_width_observations'] == 2
    assert result.loc['residual_MLP', 'model_finite_width_observations'] == 3
    assert result.loc['T', 'model_missing_boundary_observations'] == 1
    assert result.loc['T', 'median_width_days'] == 10.
    assert result.loc['residual_MLP', 'median_width_days'] == 15.

def test_zero_error_denominator_includes_terminal_visits_and_statistics_keep_counts():
    audit = importlib.import_module('research.iowa_beta_qc.precision_audit')
    predicted, labels = small_cohort()
    predicted.loc[predicted.source.eq('C2D2'), 'stage_index'] = [16, 0]
    labels.loc[labels.source.eq('C2D2'), 'stage_index'] = [16, 0]
    frame = audit.enrich_predictions(predicted, labels)
    zeros = audit.zero_error_statistics(frame)
    assert zeros.observations.eq(2).all()
    assert zeros.zero_error_observations.eq(1).all()
    assert zeros.zero_error_fraction.eq(.5).all()
    assert zeros.terminal_observations.eq(1).all()
    statistics = audit.reporting_statistics(frame)
    assert set(statistics.statistic) == {'maximum', 'replicate_mean'}
    assert statistics.observations.eq(1).all()
    assert statistics.source.eq('C2D2').all()
    assert statistics.loc[statistics.statistic.eq('replicate_mean') &
        statistics.family.eq('residual_MLP') & statistics.metric.eq('bias_days'), 'value'].item() == -1.

def test_run_is_additive_and_records_actual_minimum_bootstrap_support(tmp_path):
    import json
    from research.iowa_beta_qc.data import sha
    audit = importlib.import_module('research.iowa_beta_qc.precision_audit')
    predicted, labels = small_cohort()
    ((observation_directory(tmp_path))).mkdir(); (tmp_path / 'analysis').mkdir()
    labels.to_csv((dataset_file(tmp_path, 'labels.csv.gz')), index=False)
    pd.DataFrame(dict(u=range(6), random_group=['x0', 'x0', 'y0', 'z0', 'p0', 'q0'])).to_csv(
        (dataset_file(tmp_path, 'units.csv.gz')), index=False)
    ((dataset_file(tmp_path, 'manifest.json'))).write_text('{"synthetic":true}')
    original = tmp_path / 'analysis/day_summary.json'; original.write_text('{"frozen":true}')
    frames = []
    for protocol in audit.PROTOCOLS:
        case = protocol + '_test'
        frames.append(predicted.assign(protocol=protocol, case=case))
        folder = tmp_path / 'fits' / case; folder.mkdir(parents=True)
        schedule = np.tile(np.arange(17.) * 10, (6, 1))
        np.savez_compressed(folder / 'stage_schedules.npz', u=np.arange(6), stage_order=STAGES,
            **{family: schedule for family in FAMILIES})
        fitted = dict(complete=True, fitting=dict(selected=dict(nonlinear_T=dict(response='beta', curvature=.25)),
            residual_baseline_family='nonlinear_T', residual_baseline_curvature=.25))
        (folder / 'fit_receipt.json').write_text(json.dumps(fitted))
        (folder / 'complete.json').write_text(json.dumps(dict(complete=True,
            files={name: sha(folder / name) for name in ['stage_schedules.npz', 'fit_receipt.json']})))
    pd.concat(frames).to_csv(tmp_path / 'analysis/day_predictions.csv.gz', index=False)
    frozen = {path: sha(path) for path in tmp_path.rglob('*') if path.is_file()}
    summary = audit.run(tmp_path, replicates=40)
    assert summary['complete'] and summary['dwd_germany_only']
    assert summary['bootstrap']['minimum_source_cohort_observations'] == 2
    assert summary['bootstrap']['minimum_source_cohort_weather_cells'] == 2
    assert summary['fitted_beta_curvatures'] == [.25]
    assert summary['release_connected_location_year_groups'] == 5
    assert all(verify_recorded_hash(path, digest) for path, digest in frozen.items())
    assert all(verify_recorded_hash(tmp_path / 'analysis' / name, digest) for name, digest in summary['outputs'].items())
    source = pd.read_csv(tmp_path / 'analysis/precision_source_scores.csv')
    assert len(source) == 3 * 2 * 5 * 2
    assert set(source.source) == {'DWD', 'C2D2'}
    assert all(path.name.startswith('precision_') for path in tmp_path.rglob('*')
        if path.is_file() and path not in frozen)
