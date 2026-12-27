"""Contracts for model-specific prediction, calibration and validation packages."""

from simulation.common.weather_store import open_native_inputs
from data_paths import dataset_file, observation_directory

import importlib

from pathlib import Path

import numpy as np

import pandas as pd

import pytest

ROOT = Path(__file__).resolve().parents[2]

MODELS = {'linear_thermal': 'T', 'beta_thermal': 'nonlinear_T', 'random_forest': 'residual_RF',
          'mlp': 'residual_MLP', 'transformer': 'thermal_transformer'}

def test_only_the_five_current_model_packages_are_active():
    active = {path.name for path in (ROOT / 'model').iterdir()
        if path.is_dir() and (path / '__init__.py').exists()}
    assert active == set(MODELS) | {'common'}
    for name in MODELS:
        module = importlib.import_module(f'model.{name}.model')
        assert callable(module.predict)
    for obsolete in ['maize_phenology', 'T', 'nonlinear_T', 'residual_RF', 'residual_MLP', 'thermal_transformer', 'retired_ensemble']:
        assert not (ROOT / 'model' / obsolete).exists()
    for obsolete in ['joint.py', '_wrapper.py', 'make_example.py']:
        assert not (ROOT / 'model' / obsolete).exists()

@pytest.mark.parametrize('name', MODELS)
def test_each_model_has_calibration_and_validation_entrypoints(name):
    calibration = importlib.import_module(f'simulation.{name}.calibration')
    validation = importlib.import_module(f'simulation.{name}.validation')
    assert callable(calibration.calibrate) and callable(validation.validate)

def test_model_code_contains_no_fitting_optimizers():
    import ast
    for path in (ROOT / 'model').rglob('*.py'):
        if 'vendor' in path.parts:
            continue
        source = path.read_text()
        assert 'torch.optim.' not in source, path
        tree = ast.parse(source)
        assert not any(isinstance(node, ast.ImportFrom) and
            (node.module or '').startswith('simulation') for node in ast.walk(tree)), path
        assert not any(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and
            node.name in ['fit_bundle', '_thermal_fit', '_residual_fit', '_neural_fit'] for node in ast.walk(tree)), path

def test_current_and_archived_validation_designs_are_explicit():
    from simulation.runner import design, archived_design
    assert len(design()) == 11
    assert {c.cutoff for c in design() if c.protocol == 'temporal'} == {2011}
    assert len(archived_design()) == 12

def test_temperature_responses_match_the_original_reference():
    from model.linear_thermal.model import rate as linear
    from model.beta_thermal.model import rate as beta
    with np.load(ROOT / 'simulation/tests/data/before_reorganization.npz') as z:
        np.testing.assert_array_equal(linear(z['temperature_grid']), z['linear_rate'])
        for k in [.25, .5, 1., 2., 4.]:
            np.testing.assert_array_equal(beta(z['temperature_grid'], k), z['beta_rate__' + str(k)])

def test_calibration_matches_the_original_three_update_fit():
    from simulation.linear_thermal.calibration import calibrate as linear
    from simulation.beta_thermal.calibration import calibrate as beta
    n, horizon = 6, 80
    raw = np.full((n, horizon, 3), 12., np.float32)
    raw[:, :, :2] = np.array([12., 15., 18., 21., 24., 27.])[:, None, None]
    units = pd.DataFrame(dict(u=range(n), site=[f's{i}' for i in range(n)],
        site_year=[f's{i}|2020' for i in range(n)], block=[f'b{i}' for i in range(n)]))
    dates = pd.DataFrame([dict(u=i, head=h, observed=3.+h*2., site=f's{i}', site_year=f's{i}|2020')
        for i in range(n) for h in range(17)])
    assessments = pd.DataFrame(columns=['u', 'visit_das', '_lo', '_hi', '_stat', 'site', 'site_year'])
    with np.load(ROOT / 'simulation/tests/data/before_reorganization.npz') as z:
        for response, fit in [('linear', linear), ('beta', beta)]:
            cache = dict(raw=raw, lengths=np.full(n, horizon), context=np.zeros((n, 5), np.float32), units=units, progress={})
            kwargs = dict(curvature=.25) if response == 'beta' else {}
            artifact = fit(cache, dates, assessments, joint_weight=.25, steps=3, seed=17, fixed=True, **kwargs)[0]
            np.testing.assert_array_equal(artifact['thresholds'], z[response + '__calibrated_thresholds'])

def test_original_sources_are_available_from_a_checked_archive():
    from simulation.provenance import verify_archive, verify_recorded_hash
    assert verify_archive()['complete']
    import json
    path = ROOT / 'data/simulation_results/iowa_beta_qc_20261029/fits/random_f0_w0.25/complete.json'
    receipt = json.loads(path.read_text())
    for name, digest in receipt['signature']['code_sha256'].items():
        assert verify_recorded_hash(ROOT / name, digest)

def test_shared_validation_reports_signed_day_errors():
    from simulation.common.validation import score_schedules
    schedule = np.tile(np.arange(17) * 5. + 10., (3, 1))
    labels = pd.DataFrame(dict(stage_index=[0, 1, 2], elapsed_days=[8., 17., 21.],
        observation_role=['stage_onset_date', 'stage_onset_date', 'stage_at_visit']))
    result = score_schedules(schedule, labels)
    assert result['count'] == 3
    assert result['MAE_d'] == pytest.approx(4/3)
    assert result['bias_d'] == 0

def test_all_saved_fits_match_the_reference_after_reorganization():
    from model.api import load, predict
    import torch
    torch.set_num_threads(2)
    base = ROOT / 'data/simulation_results/iowa_beta_qc_20261029'
    with open_native_inputs(dataset_file(base, 'native_inputs.npz')) as z:
        raw, lengths, context = (z[k] for k in ['raw', 'lengths', 'context'])
    units = pd.read_csv((dataset_file(base, 'units.csv.gz')), low_memory=False)
    with np.load(ROOT / 'simulation/tests/data/before_reorganization.npz') as reference:
        cases = sorted(key[:-5] for key in reference.files if key.endswith('__ids'))
        assert len(cases) == 12
        for case in cases:
            ids = reference[case + '__ids']
            for family in MODELS.values():
                artifact = load(base / 'fits' / case / 'model' / family / 'model.json')
                actual = predict(artifact, raw, lengths, context, units, ids)
                np.testing.assert_allclose(actual, reference[case + '__' + family], atol=1e-10, rtol=0, equal_nan=True)
        with pytest.raises(ValueError):
            load(base / 'fits' / cases[0] / 'bundle.pkl', family='retired_ensemble')


def test_new_fit_source_receipts_include_reference_parameters(tmp_path):
    import json
    from simulation.runner import Case, fit_signature
    folder = (observation_directory(tmp_path))
    folder.mkdir()
    (folder / 'manifest.json').write_text('{}')
    signature = fit_signature(tmp_path, Case('random'), 0)
    assert 'model/common/reference_parameters.json' in signature['code_sha256']
    assert signature['reference_parameters_sha256'] == signature['code_sha256']['model/common/reference_parameters.json']


def test_analysis_design_distinguishes_current_and_archived_experiments(tmp_path):
    import json
    from model.common.schema import FAMILIES
    from simulation.runner import experiment_design
    assert len(experiment_design(tmp_path)) == 11
    path = tmp_path / 'experiment_design.json'
    path.write_text(json.dumps(dict(families=list(FAMILIES))))
    assert len(experiment_design(tmp_path)) == 11
    path.write_text(json.dumps(dict(families=[*FAMILIES, 'retired_entry'])))
    assert len(experiment_design(tmp_path)) == 12


def test_reproduction_rejects_missing_retained_model_columns(tmp_path):
    import json
    from research.iowa_beta_qc.reproduce import compare_tables
    left, right = tmp_path / 'reference', tmp_path / 'new'
    left.mkdir(); right.mkdir()
    (left / 'summary.json').write_text(json.dumps(dict(outputs=['values.csv'])))
    pd.DataFrame(dict(label_id=['a'], T_error_days=[2.])).to_csv(left / 'values.csv', index=False)
    pd.DataFrame(dict(label_id=['a'])).to_csv(right / 'values.csv', index=False)
    with pytest.raises(AssertionError):
        compare_tables(left, right)


def test_reproduction_excludes_only_archived_model_columns(tmp_path):
    import json
    from model.common.schema import FAMILIES
    from research.iowa_beta_qc.reproduce import BASE, compare_tables
    original = json.loads((BASE / 'experiment_design.json').read_text())['families']
    retired = next(family for family in original if family not in FAMILIES)
    left, right = tmp_path / 'reference', tmp_path / 'new'
    left.mkdir(); right.mkdir()
    (left / 'summary.json').write_text(json.dumps(dict(outputs=['values.csv'])))
    frame = pd.DataFrame(dict(label_id=['a'], T_error_days=[2.]))
    frame.assign(**{retired + '_error_days': [3.]}).to_csv(left / 'values.csv', index=False)
    frame.to_csv(right / 'values.csv', index=False)
    assert compare_tables(left, right) == 1


def test_retained_model_rows_exclude_unused_archive_entries():
    from model.common.schema import FAMILIES
    from research.iowa_beta_qc.published_models import retained_rows
    frame = pd.DataFrame(dict(family=[*FAMILIES, 'retired_entry'], value=range(6)))
    selected = retained_rows(frame)
    assert selected.family.tolist() == list(FAMILIES)
    assert selected.value.tolist() == list(range(5))


def test_completed_fit_verification_rejects_changed_reference_parameters(tmp_path, monkeypatch):
    from simulation import provenance
    source = tmp_path / 'model/example.py'
    source.parent.mkdir()
    source.write_text('value = 1\n')
    parameters = tmp_path / 'model/common/reference_parameters.json'
    parameters.parent.mkdir()
    parameters.write_text('{"base": 8}')
    signature = dict(code_sha256={'model/example.py': provenance.sha(source)},
        reference_parameters_sha256=provenance.sha(parameters))
    monkeypatch.setattr(provenance, 'ROOT', tmp_path)
    assert provenance.verify_sources(signature)['complete']
    parameters.write_text('{"base": 9}')
    with pytest.raises(ValueError, match='reference parameters'):
        provenance.verify_sources(signature)


def test_beta_prediction_does_not_delegate_to_linear_model(monkeypatch):
    from model.linear_thermal import model as linear
    from model.beta_thermal import model as beta

    def reject_linear_prediction(*args, **kwargs):
        raise AssertionError('Beta prediction must not call the linear model predictor')

    monkeypatch.setattr(linear, 'predict', reject_linear_prediction)
    raw = np.zeros((2, 80, 3), np.float32)
    raw[:, :, :2] = np.array([12., 24.])[:, None, None]
    lengths = np.array([80, 80])
    thresholds = np.linspace(10., 340., 17).astype(np.float32)
    artifact = dict(kind='thermal', response='beta', curvature=.25, thresholds=thresholds)
    result = beta.predict(artifact, raw, lengths, np.zeros((2, 5)), pd.DataFrame(dict(u=[0, 1])), [0, 1])
    expected = np.maximum(0., thresholds[None] / beta.rate([12., 24.], .25)[:, None] - 1.)
    np.testing.assert_allclose(result, expected, rtol=0, atol=3e-5)


def test_both_thermal_models_use_the_common_prediction_function():
    from model.linear_thermal import model as linear
    from model.beta_thermal import model as beta
    from model.common import schedules
    assert linear.predict.__globals__.get('predict_thermal') is getattr(schedules, 'predict_thermal', None)
    assert beta.predict.__globals__.get('predict_thermal') is getattr(schedules, 'predict_thermal', None)
    assert callable(getattr(schedules, 'predict_thermal', None))
