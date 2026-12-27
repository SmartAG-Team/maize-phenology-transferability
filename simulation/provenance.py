"""Explicit verification of current files and immutable historical source bytes."""

from data_paths import dataset_file, resolve_legacy_path, release_directory
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / 'data/other/provenance/source_before_model_simulation_20261101'
DATA_SOURCE_ARCHIVE = ROOT / 'data/other/provenance/data_source_before_layout_20261101'
LEGACY_DATA_ARCHIVE = ROOT / 'data/other/provenance/legacy_data_20261101'
PAPER_ARCHIVE = ROOT / 'data/other/provenance/paper_consolidation_20261101'
WEATHER_ARCHIVE = ROOT / 'data/other/provenance/weather_consolidation_20261101'
SOURCE_BALANCE_ARCHIVE = ROOT / 'data/other/provenance/source_balance_20261108'


@lru_cache(maxsize=1)
def _source_balance_index():
    path = SOURCE_BALANCE_ARCHIVE / 'index.json'
    if not path.exists():
        return None
    index = json.loads(path.read_text())
    if sha(SOURCE_BALANCE_ARCHIVE / index['archive']) != index['archive_sha256']:
        raise ValueError('Source-balance provenance archive checksum differs')
    return index


@lru_cache(maxsize=1)
def _index():
    return json.loads((ARCHIVE / 'index.json').read_text())


def sha(path):
    path=resolve_legacy_path(path)
    if not path.is_file():return archived_digest(path)
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def source_bytes(relative):
    """Read an original source explicitly from the provenance archive."""
    with ZipFile(ARCHIVE / _index()['archive']) as archive:
        return archive.read(str(relative))


@lru_cache(maxsize=1)
def _data_source_index():
    path = DATA_SOURCE_ARCHIVE / 'index.json'
    if not path.exists():
        return None
    index = json.loads(path.read_text())
    if sha(DATA_SOURCE_ARCHIVE / index['archive']) != index['archive_sha256']:
        raise ValueError('Historical data-source archive checksum differs')
    return index


@lru_cache(maxsize=1)
def _legacy_data_index():
    path = LEGACY_DATA_ARCHIVE / 'index.json'
    if not path.exists():
        return None
    index = json.loads(path.read_text())
    if sha(LEGACY_DATA_ARCHIVE / index['archive']) != index['archive_sha256']:
        raise ValueError('Historical data archive checksum differs')
    return index


@lru_cache(maxsize=1)
def _paper_consolidation_index():
    path = PAPER_ARCHIVE / 'index.json'
    if not path.exists():
        return None
    index = json.loads(path.read_text())
    if sha(PAPER_ARCHIVE / index['archive']) != index['archive_sha256']:
        raise ValueError('Historical paper archive checksum differs')
    return index


@lru_cache(maxsize=1)
def _weather_index():
    path=WEATHER_ARCHIVE/'index.json'
    if not path.exists():return None
    index=json.loads(path.read_text())
    if sha(WEATHER_ARCHIVE/index['archive'])!=index['archive_sha256']:
        raise ValueError('Original weather archive checksum differs')
    return index


def recorded_bytes(path):
    path=resolve_legacy_path(path)
    if path.is_file():return path.read_bytes()
    relative=str(path.relative_to(ROOT));index=_weather_index()
    if index is None or relative not in index['files']:raise FileNotFoundError(path)
    with ZipFile(WEATHER_ARCHIVE/index['archive']) as archive:data=archive.read(relative)
    if hashlib.sha256(data).hexdigest()!=index['files'][relative]:raise ValueError('Original weather member checksum differs')
    return data


@lru_cache(maxsize=1024)
def archived_digest(path):
    path=resolve_legacy_path(path);relative=str(path.relative_to(ROOT));index=_weather_index()
    if index is None or relative not in index['files']:raise FileNotFoundError(path)
    with ZipFile(WEATHER_ARCHIVE/index['archive']) as archive:
        with archive.open(relative) as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
    if digest!=index['files'][relative]:raise ValueError('Original weather member checksum differs')
    return digest


def verify_recorded_hash(path, expected):
    """Verify a recorded version against current bytes or its archived original."""
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    path = resolve_legacy_path(path)
    if path.is_file() and sha(path) == expected:
        return True
    try:
        relative = str(path.relative_to(ROOT))
    except ValueError:
        return False
    balance_index = _source_balance_index()
    if balance_index is not None and balance_index['files'].get(relative) == expected:
        with ZipFile(SOURCE_BALANCE_ARCHIVE / balance_index['archive']) as archive:
            return hashlib.sha256(archive.read(relative)).hexdigest() == expected
    weather_index=_weather_index()
    if weather_index is not None and weather_index['files'].get(relative)==expected:
        return archived_digest(path)==expected
    paper_index = _paper_consolidation_index()
    if paper_index is not None:
        for row in paper_index['files']:
            if (row['retention'] == 'archived_original' and row['canonical'] == relative
                    and row['sha256'] == expected):
                with ZipFile(PAPER_ARCHIVE / paper_index['archive']) as archive:
                    if archive.getinfo(row['original']).file_size != row['bytes']:
                        return False
                    with archive.open(row['original']) as stream:
                        return hashlib.file_digest(stream, 'sha256').hexdigest() == expected
    if _index()['files'].get(relative) == expected:
        return hashlib.sha256(source_bytes(relative)).hexdigest() == expected
    data_index = _data_source_index()
    if data_index is not None and data_index['files'].get(relative) == expected:
        with ZipFile(DATA_SOURCE_ARCHIVE / data_index['archive']) as archive:
            return hashlib.sha256(archive.read(relative)).hexdigest() == expected
    legacy_index = _legacy_data_index()
    if legacy_index is not None and legacy_index['files'].get(relative) == expected:
        member = legacy_index['members'][relative]
        with ZipFile(LEGACY_DATA_ARCHIVE / legacy_index['archive']) as archive:
            if archive.getinfo(member['archive_member']).file_size != member['size_bytes']:
                return False
            with archive.open(member['archive_member']) as stream:
                return hashlib.file_digest(stream, 'sha256').hexdigest() == expected
    return False


def verify_archive():
    index = _index()
    assert sha(ARCHIVE / index['archive']) == index['archive_sha256']
    with ZipFile(ARCHIVE / index['archive']) as archive:
        for name, digest in index['files'].items():
            assert hashlib.sha256(archive.read(name)).hexdigest() == digest, name
    return dict(complete=True, original_source_files=len(index['files']))


def verify_sources(signature):
    files = signature.get('code_sha256', {})
    if not files:
        raise ValueError('A fitted receipt must identify its source files')
    for name, digest in files.items():
        if not verify_recorded_hash(ROOT / name, digest):
            raise ValueError('Fitted source checksum differs: ' + name)
    if 'reference_parameters_sha256' in signature:
        path = ROOT / 'model/common/reference_parameters.json'
        if not verify_recorded_hash(path, signature['reference_parameters_sha256']):
            raise ValueError('Fitted reference parameters differ')
    if 'ocm_source_sha256' in signature:
        expected = signature['ocm_source_sha256']
        candidates = [path for path, digest in _index()['files'].items()
            if path.endswith('/vendor/open_crop_model/PROVENANCE.json') and digest == expected]
        if not candidates or not any(verify_recorded_hash(ROOT / path, expected) for path in candidates):
            raise ValueError('Original thermal-reference provenance differs')
    return dict(complete=True, checked_sources=len(files))


def verify_existing_case(folder, *, dataset_manifest=None):
    folder = resolve_legacy_path(folder)
    receipt = json.loads((folder / 'complete.json').read_text())
    if not receipt.get('complete'):
        raise ValueError('Incomplete fitted case: ' + folder.name)
    if dataset_manifest is not None and receipt['signature']['dataset_manifest_sha256'] != sha(dataset_manifest):
        raise ValueError('Fitted dataset differs: ' + folder.name)
    verify_sources(receipt['signature'])
    for name, digest in receipt['files'].items():
        if sha(folder / name) != digest:
            raise ValueError('Fitted artifact differs: ' + str(folder / name))
    return receipt


def verify_frozen_release(base, *, require_analysis=True):
    """Check predecessor artifacts needed as observation-source provenance."""
    base = release_directory(base)
    manifest = json.loads(((dataset_file(base, 'manifest.json'))).read_text())
    for name, digest in manifest['output_sha256'].items():
        if not verify_recorded_hash((dataset_file(base, name)), digest):
            raise ValueError('Source dataset differs: ' + name)
    cases = sorted((base / 'fits').glob('*/complete.json'))
    if not cases:
        raise ValueError('Source release has no completed fits')
    for path in cases:
        verify_existing_case(path.parent, dataset_manifest=(dataset_file(base, 'manifest.json')))
    if require_analysis:
        summary = json.loads((base / 'analysis/day_summary.json').read_text())
        for name, digest in summary['output_sha256'].items():
            if not verify_recorded_hash(base / 'analysis' / name, digest):
                raise ValueError('Source analysis differs: ' + name)
    return dict(complete=True, cases=len(cases))
