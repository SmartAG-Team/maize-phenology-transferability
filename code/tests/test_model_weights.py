"""Actual model-specific weights, standalone loading and numerical compatibility."""

from simulation.common.weather_store import open_native_inputs
from data_paths import dataset_file
import json
from pathlib import Path
import pickle
import shutil

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'data/simulation_results/iowa_beta_qc_20261029'
CASE = 'spatial_f0_w0.25'


def test_export_writes_only_each_models_actual_weights(tmp_path):
    from simulation.checkpoints import export_bundle
    from model.common.schema import MODEL_FOLDERS
    from model.api import load
    paths = export_bundle(BASE / 'fits' / CASE / 'bundle.pkl', model_root=tmp_path, experiment='test')
    assert set(paths) == set(MODEL_FOLDERS)
    for family, path in paths.items():
        assert path == tmp_path / MODEL_FOLDERS[family] / 'weights/test' / CASE / 'model.json'
        index = json.loads(path.read_text())
        with path.with_name('weights.pkl').open('rb') as stream:
            checkpoint = pickle.load(stream)
        assert set(checkpoint['models']) == {family}
        assert set(checkpoint['links']) == {family}
        model = load(path)
        assert model.family == family
        assert set(model.bundle['models']) == {family}
        assert index['source']['bundle_sha256']
        if family in ['residual_RF', 'residual_MLP']:
            assert checkpoint['models'][family]['base']['response'] == 'beta'
    before = {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in tmp_path.rglob('*') if path.is_file()}
    assert export_bundle(BASE / 'fits' / CASE / 'bundle.pkl', model_root=tmp_path, experiment='test') == paths
    assert all(path.read_bytes() == data and path.stat().st_mtime_ns == timestamp for path, (data, timestamp) in before.items())


def test_checkpoint_load_is_independent_of_the_original_bundle_and_checks_hashes(tmp_path):
    from simulation.checkpoints import export_bundle
    from model.api import load, predict, save_family_indexes
    paths = export_bundle(BASE / 'fits' / CASE / 'bundle.pkl', model_root=tmp_path / 'export', experiment='test')
    path = paths['residual_MLP']
    portable = tmp_path / 'portable'
    shutil.copytree(path.parent, portable)
    index_path = portable / 'model.json'
    index = json.loads(index_path.read_text())
    index['source']['fit_directory'] = 'missing_original_fit'
    index_path.write_text(json.dumps(index))
    portable_model = load(index_path)
    assert portable_model.family == 'residual_MLP'
    raw = np.full((1, 367, 3), 12., np.float32)
    raw[:, :, 1] = 20.
    lengths = np.array([367])
    context = np.array([[12., 8., 0., 1., 12.]], np.float32)
    units = pd.DataFrame(dict(u=[0]))
    actual = predict(portable_model, raw, lengths, context, units, [0])
    expected = predict(load(path), raw, lengths, context, units, [0])
    assert np.isfinite(actual).any()
    np.testing.assert_array_equal(actual, expected)
    with pytest.raises(ValueError, match='joint calibration bundle'):
        save_family_indexes(portable / 'weights.pkl')
    with pytest.raises(ValueError, match='joint calibration bundle'):
        export_bundle(portable / 'weights.pkl', model_root=tmp_path / 'invalid', experiment='test')
    with pytest.raises(ValueError, match='family'):
        load(index_path, 'residual_RF')
    weights = portable / 'weights.pkl'
    weights.write_bytes(weights.read_bytes() + b'changed')
    with pytest.raises(ValueError, match='checksum'):
        load(index_path)


def test_checkpoint_validation_cli_resolves_the_original_split_memberships(tmp_path):
    from simulation.checkpoints import export_bundle
    from model.common.checkpoints import fit_directory
    paths = export_bundle(BASE / 'fits' / CASE / 'bundle.pkl', model_root=tmp_path, experiment='test')
    for path in paths.values():
        assert fit_directory(path) == (BASE / 'fits' / CASE).resolve()
    legacy = BASE / 'fits' / CASE / 'model/nonlinear_T/model.json'
    assert fit_directory(legacy) == (BASE / 'fits' / CASE).resolve()


def test_all_published_checkpoints_reproduce_original_predictions():
    from model.api import load, predict
    from model.common.schema import MODEL_FOLDERS
    from simulation.runner import design
    import torch
    torch.set_num_threads(2)
    with open_native_inputs(dataset_file(BASE, 'native_inputs.npz')) as z:
        raw, lengths, context = (z[name] for name in ['raw', 'lengths', 'context'])
    units = pd.read_csv((dataset_file(BASE, 'units.csv.gz')), low_memory=False)
    reference = ROOT / 'simulation/tests/data/before_reorganization.npz'
    with np.load(reference) as saved:
        for case in design():
            ids = saved[case.name + '__ids']
            for family, folder in MODEL_FOLDERS.items():
                path = ROOT / 'model' / folder / 'weights' / BASE.name / case.name / 'model.json'
                assert path.is_file(), path
                model = load(path)
                actual = predict(model, raw, lengths, context, units, ids)
                np.testing.assert_allclose(actual, saved[case.name + '__' + family], rtol=0, atol=1e-10, equal_nan=True)
    expected_cases = {case.name for case in design()}
    for family, folder in MODEL_FOLDERS.items():
        catalogue = json.loads((ROOT / 'model' / folder / 'weights' / BASE.name / 'index.json').read_text())
        assert catalogue['family'] == family
        assert set(catalogue['cases']) == expected_cases


def test_interrupted_checkpoint_export_recovers_without_rewriting_weights(tmp_path):
    from simulation.checkpoints import export_bundle
    from model.api import load
    source = BASE / 'fits' / CASE / 'bundle.pkl'
    paths = export_bundle(source, model_root=tmp_path, experiment='test')
    path = paths['residual_MLP']
    weights = path.with_name('weights.pkl')
    original, modified = weights.read_bytes(), weights.stat().st_mtime_ns
    shutil.copy2(path, path.with_name('model.pending.json'))
    path.unlink()
    recovered = export_bundle(source, model_root=tmp_path, experiment='test')
    assert recovered == paths
    assert weights.read_bytes() == original and weights.stat().st_mtime_ns == modified
    assert load(path).family == 'residual_MLP'


@pytest.mark.parametrize('damage', ['weights', 'source'])
def test_interrupted_export_rejects_corrupt_or_unrelated_weights(tmp_path, damage):
    from simulation.checkpoints import export_bundle
    source = BASE / 'fits' / CASE / 'bundle.pkl'
    paths = export_bundle(source, model_root=tmp_path, experiment='test')
    path = paths['residual_MLP']
    pending = path.with_name('model.pending.json')
    index = json.loads(path.read_text())
    if damage == 'weights':
        weights = path.with_name('weights.pkl')
        weights.write_bytes(weights.read_bytes() + b'changed')
    else:
        index['source']['bundle_sha256'] = '0' * 64
    pending.write_text(json.dumps(index))
    path.unlink()
    with pytest.raises(ValueError, match='checksum|another fit'):
        export_bundle(source, model_root=tmp_path, experiment='test')
    assert not path.exists()
