"""Historical payload verification must survive removal of working copies."""
import hashlib
import importlib.util
import json
from pathlib import Path
from zipfile import ZipFile

import pytest


ROOT = Path(__file__).resolve().parents[2]


def test_recorded_hash_reads_exact_archived_bytes_without_extracting(tmp_path, monkeypatch):
    from simulation import provenance

    payload = b'original historical observations\x00\xff\n'
    digest = hashlib.sha256(payload).hexdigest()
    relative = 'data/phen_ob/archive_regression_fixture/labels.csv.gz'
    with ZipFile(tmp_path / 'archive.zip', 'w') as archive:
        archive.writestr(relative, payload)
    (tmp_path / 'index.json').write_text(json.dumps({
        'archive': 'archive.zip',
        'archive_sha256': hashlib.sha256((tmp_path / 'archive.zip').read_bytes()).hexdigest(),
        'files': {relative: digest},
        'members': {relative: {'original_path': relative, 'archive_member': relative,
                               'size_bytes': len(payload), 'sha256': digest}},
    }))
    monkeypatch.setattr(provenance, 'LEGACY_DATA_ARCHIVE', tmp_path, raising=False)
    if hasattr(provenance, '_legacy_data_index'):
        provenance._legacy_data_index.cache_clear()
    try:
        old = ROOT / 'data/results/archive_regression_fixture/data/labels.csv.gz'
        assert provenance.verify_recorded_hash(old, digest)
        assert not provenance.verify_recorded_hash(old, '0' * 64)
        assert not (ROOT / relative).exists()
        # Even a valid replacement container must not validate changed member bytes.
        with ZipFile(tmp_path / 'archive.zip', 'w') as archive:
            archive.writestr(relative, payload[:-2] + b'!\n')
        index = json.loads((tmp_path / 'index.json').read_text())
        index['archive_sha256'] = hashlib.sha256((tmp_path / 'archive.zip').read_bytes()).hexdigest()
        (tmp_path / 'index.json').write_text(json.dumps(index))
        provenance._legacy_data_index.cache_clear()
        assert not provenance.verify_recorded_hash(old, digest)
    finally:
        if hasattr(provenance, '_legacy_data_index'):
            provenance._legacy_data_index.cache_clear()


def _archive_script():
    spec = importlib.util.spec_from_file_location('legacy_data_cleanup', ROOT / 'code/scripts/archive_legacy_data.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cleanup_archives_verified_payloads_and_preserves_current_tables(tmp_path):
    script = _archive_script()
    payloads = {
        'data/phen_ob/old_release/labels.csv': b'old observations\n',
        'data/weather/old_release/weather.npz': b'old weather\x00',
        'data/simulation_results/old_release/fit.pkl': b'old model\x00',
        'data/other/example/complete.json': b'{"old": true}\n',
        'SOURCE_PROVENANCE.json': b'{"source": true}\n',
        'docs/superpowers/plans/history.md': b'old process plan\n',
    }
    retained = [
        'data/phen_ob/sites.csv', 'data/weather/weather.csv.gz',
        'data/phen_ob/iowa_beta_qc_20261029/labels.csv.gz',
        'data/phen_ob/dwd_c2d2_iowa_qc_20261029/phenology_observations.csv',
        'data/weather/iowa_beta_qc_20261029/native_inputs.npz',
        'data/simulation_results/iowa_beta_qc_20261029/complete.json',
        'data/other/provenance/previous/index.json',
        'data/other/new_current_metadata.json',
    ]
    for name, payload in payloads.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    for name in retained:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'current\n')
    (tmp_path / 'data/simulation_results/model_simulations').mkdir()
    report = script.archive_legacy_data(tmp_path, execute=True)
    destination = tmp_path / 'data/other/provenance/legacy_data_20261101'
    index = json.loads((destination / 'index.json').read_text())
    assert report['archived_files'] == 6
    assert report['all_archived_members_verified'] is True
    with ZipFile(destination / 'archive.zip') as archive:
        for name, payload in payloads.items():
            assert archive.read(name) == payload
            assert index['members'][name]['size_bytes'] == len(payload)
            assert not (tmp_path / name).exists()
    assert all((tmp_path / name).read_bytes() == b'current\n' for name in retained)
    assert not (tmp_path / 'data/simulation_results/model_simulations').exists()
    assert not (tmp_path / 'docs').exists()


def test_cleanup_aborts_before_removal_when_recorded_bytes_differ(tmp_path):
    script = _archive_script()
    path = tmp_path / 'data/phen_ob/old_release/labels.csv'
    path.parent.mkdir(parents=True)
    path.write_bytes(b'changed\n')
    metadata = tmp_path / 'data/other/layout_migration_20261101.json'
    metadata.parent.mkdir(parents=True)
    metadata.write_text(json.dumps({'files': [{
        'new': 'data/phen_ob/old_release/labels.csv', 'bytes': 9,
        'sha256': hashlib.sha256(b'original\n').hexdigest(),
    }]}))
    with pytest.raises(ValueError, match='recorded'):
        script.archive_legacy_data(tmp_path, execute=True)
    assert path.read_bytes() == b'changed\n'
