"""Direct checks of signed temporal inconsistencies and fair pooled support."""

from data_paths import dataset_file, observation_directory

from simulation.provenance import verify_recorded_hash

import numpy as np

import pandas as pd

import pytest

import json

from dataclasses import asdict

from research.iowa_beta_qc.day_metrics import stage_interval_error, clustered_estimates, _scores, paired_contrasts

from simulation.calibration import FAMILIES

def test_interval_sign_boundaries_and_exact_stage_agreement():
    schedule = np.tile(np.arange(17.) * 10 + 5, (7, 1))
    days = np.array([20., 25., 29., 35., 40., 164., 200.])
    stages = np.array([2, 2, 2, 2, 2, 16, 16])
    np.testing.assert_allclose(stage_interval_error(schedule, stages, days),
        [5., 0., 0., 0., -5., 1., 0.])
    # A transition belongs to the next categorical stage, yet both closed
    # adjacent intervals have zero minimum temporal inconsistency at the tie.
    np.testing.assert_allclose(stage_interval_error(schedule[:2], [2, 3], [35, 35]), [0, 0])

def test_unresolved_lower_is_missing_and_next_censoring_has_archived_window():
    schedule = np.tile(np.arange(17.) * 10 + 5, (6, 1))
    schedule[0, 2] = np.nan
    schedule[1:, 3:] = np.nan
    result = stage_interval_error(schedule, [2] * 6, [30, 20, 30, 366, 367, -1])
    np.testing.assert_allclose(result, [np.nan, 5, 0, 0, np.nan, np.nan], equal_nan=True)
    schedule[-1, 2] = np.nan
    assert np.isnan(stage_interval_error(schedule[-1:], [2], [30])[0])

def test_invalid_stage_order_rejected():
    schedule = np.tile(np.arange(17.), (1, 1))
    schedule[0, 3] = 1
    with pytest.raises(ValueError, match='ordered'):
        stage_interval_error(schedule, [2], [2.5])

def test_observations_equal_weight_and_whole_cell_bootstrap_is_deterministic():
    frame = pd.DataFrame({'weather_cell': ['a', 'a', 'b']})
    values = np.array([[0., -2.], [0., -2.], [9., 4.]])
    estimates = clustered_estimates(frame, values, replicates=1000)
    assert estimates == clustered_estimates(frame, values, replicates=1000)
    assert estimates[0]['value'] == 3.
    assert estimates[1]['value'] == 0.
    assert estimates[0]['low'] == 0. and estimates[0]['high'] == 9.
    assert estimates[0]['observations'] == 3 and estimates[0]['locations'] == 2

def test_all_family_comparisons_share_support_and_availability_keeps_denominator():
    frame = pd.DataFrame({'weather_cell': ['a', 'b', 'c'], 'common_finite': [True, False, True]})
    for family in FAMILIES:
        frame[family + '_error_days'] = [1., 100., -3.]
    frame.loc[1, FAMILIES[-1] + '_error_days'] = np.nan
    scores = pd.DataFrame(_scores(frame, 0, protocol='random'))
    assert scores.loc[scores.metric.eq('mae_days'), 'value'].eq(2.).all()
    assert scores.loc[scores.metric.eq('bias_days'), 'value'].eq(-1.).all()
    assert scores.loc[~scores.metric.eq('availability'), 'observations'].eq(2).all()
    available = scores[scores.metric.eq('availability')].set_index('family')
    assert available.loc[FAMILIES[-1], 'value'] == 2 / 3
    assert available.observations.eq(3).all()

def test_paired_changes_use_exact_labels_and_common_support_across_both_protocols():
    frames = []
    for protocol in ['random', 'spatial', 'temporal_2011', 'temporal_2016']:
        q = pd.DataFrame(dict(protocol=protocol, label_id=['x', 'y', 'z'],
            weather_cell=['a', 'b', 'c'], stage_index=[0, 1, 2],
            source=['DWD', 'C2D2', 'DWD'], elapsed_days=[10., 20., 30.],
            common_finite=[True, protocol == 'random', protocol != 'random']))
        for family in FAMILIES:
            q[family + '_error_days'] = [2., 100., 100.] if protocol == 'random' else [-5., 0., 0.]
        frames.append(q.iloc[::-1] if protocol == 'spatial' else q)
    result = paired_contrasts(pd.concat(frames), replicates=0)
    assert result.observations.eq(1).all()
    assert result.loc[result.metric.eq('mae_days'), 'value'].eq(3.).all()
    assert result.loc[result.metric.eq('bias_days'), 'value'].eq(-7.).all()

def synthetic_release(tmp_path, monkeypatch):
    """Two tiny complete synthetic cases exercise dynamic design, never real fits."""
    from research.iowa_beta_qc import day_metrics as module, VERSION, STAGES
    from simulation.runner import Case
    from research.iowa_beta_qc.data import sha

    declared = [Case('random'), Case('spatial')]
    monkeypatch.setattr(module, 'design', lambda: declared)
    data = (observation_directory(tmp_path))
    data.mkdir()
    (data / 'manifest.json').write_text('{"synthetic":true}')
    labels = pd.DataFrame(dict(label_id=['x', 'y', 'z'], u=[0, 1, 2],
        source=['DWD', 'C2D2', 'C2D2'], weather_cell=['a', 'b', 'b']))
    labels.to_csv(data / 'labels.csv.gz', index=False)
    pd.DataFrame(dict(weather_cell=['a', 'b'])).to_csv(data / 'reference_cells.csv', index=False)
    pd.DataFrame(dict(weather_cell=['a', 'b'], en_zone=['CON', 'PAN'],
        en_zone_status=['assigned', 'assigned'])).to_csv(data / 'en_reference_cells.csv', index=False)
    for case in declared:
        folder = tmp_path / 'fits' / case.name
        folder.mkdir(parents=True)
        frame = labels.assign(unit=['u0', 'u1', 'u2'], year=2020, country='XX',
            stage=['VE', 'V1', 'R6'], stage_index=[0, 1, 16], elapsed_days=[7., 18., 180.],
            case=case.name, protocol=case.protocol, joint_weight=.25, fold=0, cutoff=0)
        prediction = np.tile(np.arange(17.) * 10 + 5, (3, 1))
        if case.protocol == 'spatial':
            prediction += 3.
        for family in FAMILIES:
            frame[family + '_date'] = prediction[np.arange(3), frame.stage_index]
            frame[family + '_stage'] = (frame.elapsed_days.to_numpy()[:, None] >= prediction).sum(1) - 1
        frame.to_csv(folder / 'predictions.csv.gz', index=False)
        np.savez_compressed(folder / 'stage_schedules.npz', u=np.arange(3),
            stage_order=np.array(STAGES), **{family: prediction for family in FAMILIES})
        # Non-executable placeholder proves analysis checks bytes without unpickling.
        (folder / 'bundle.pkl').write_bytes(b'synthetic-model-placeholder')
        labels.to_csv(folder / 'memberships.csv.gz', index=False)
        signature = dict(version=VERSION, case=asdict(case),
            dataset_manifest_sha256=sha(data / 'manifest.json'),
            code_sha256={'code/research/iowa_beta_qc/learning.py': 'synthetic-source-hash'})
        (folder / 'fit_receipt.json').write_text(json.dumps(dict(complete=True, signature=signature,
            bundle_sha256=sha(folder / 'bundle.pkl'))))
        receipt = dict(complete=True, case=asdict(case),
            signature=signature,
            train_units=0, validation_units=0, test_units=3, excluded_units=0,
            test_observations=3, seconds=0.,
            files={path.name: sha(path) for path in folder.iterdir()})
        (folder / 'complete.json').write_text(json.dumps(receipt))
    return tmp_path

def test_analysis_synthetic_release_keeps_interfaces_and_release_local_en(tmp_path, monkeypatch):
    from research.iowa_beta_qc import analysis, VERSION
    from research.iowa_beta_qc.data import sha
    base = synthetic_release(tmp_path, monkeypatch)
    summary = analysis.run(base, replicates=20)
    assert summary['complete'] and summary['completed_cases'] == summary['expected_cases'] == 2
    assert summary['version'] == VERSION
    assert summary['release_observations'] == 3 and summary['reference_cells'] == 2
    destination = base / 'analysis'
    days = json.loads((destination / 'day_summary.json').read_text())
    assert days['en_mapping'] == str((dataset_file(base, 'en_reference_cells.csv')))
    assert days['residual_baseline_family'] == 'nonlinear_T'
    assert days['overall_bootstrap'] == 20 and days['stage_bootstrap'] == 10
    for name, digest in summary['outputs'].items():
        assert verify_recorded_hash(destination / name, digest)
    overall = pd.read_csv(destination / 'day_overall.csv')
    assert set(overall.metric) == {'mae_days', 'bias_days', 'availability'}
    assert set(overall.protocol) == {'random', 'spatial'}
    assert overall[overall.metric.eq('mae_days') & overall.protocol.eq('random')].value.eq(2 / 3).all()
    np.testing.assert_allclose(overall[overall.metric.eq('mae_days') & overall.protocol.eq('spatial')].value,
        1 / 3)
    assert pd.read_csv(destination / 'cases.csv').shape[0] == 2
    assert pd.read_csv(destination / 'schedule_diagnostics.csv').shape[0] == 2 * len(FAMILIES)
    coverage = pd.read_csv(destination / 'en_coverage.csv')
    assert coverage.observations.sum() == 3
    assert set(coverage.en_zone) == {'CON', 'PAN'}
    assert not (destination / 'overall.csv').exists()

def test_fitted_artifact_checksum_and_namespace_are_enforced(tmp_path, monkeypatch):
    from research.iowa_beta_qc import day_metrics as module
    base = synthetic_release(tmp_path, monkeypatch)
    folder = next((base / 'fits').iterdir())
    bundle = folder / 'bundle.pkl'
    bundle.write_bytes(bundle.read_bytes() + b'changed')
    with pytest.raises(ValueError, match='checksum'):
        module.load_predictions(base)
    receipt_path = folder / 'complete.json'
    receipt = json.loads(receipt_path.read_text())
    receipt['signature']['version'] = 'iowa_stage_20261028'
    receipt_path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match='different release'):
        module.load_predictions(base)
