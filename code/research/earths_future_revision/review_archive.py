"""Build the exact data and code snapshot for confidential Earth's Future review."""

from __future__ import annotations

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

from simulation.common.data import BASE
from simulation.runner import design

from .reproduce import REVIEW_COLD_OUTPUTS, _hash_bindings, recorded_path
from .two_model_audit import REVIEW_DOCUMENTS
from .two_model_cold_diagnostics import OUT as COLD
from .two_model_config import CLIMATE, EVIDENCE, FAMILIES, HIST, ROOT, TRIAL
from .two_model_weather import WEATHER
from .verification import sha


VERSION = '20261120'
NAME = f'maize_phenology_earths_future_review_{VERSION}.zip'
OUTPUT = ROOT / f'outputs/earths_future_submission_{VERSION}' / NAME
REVIEW_README = Path(__file__).with_name('review_archive_readme.md')
COMPRESSED = {'.gz', '.h5', '.npz', '.zip', '.docx', '.xlsx', '.png', '.pdf'}
WEATHER_PROVENANCE = Path('data/other/provenance/weather_consolidation_20261101')
NATIVE_CACHE = 'data/weather/iowa_beta_qc_20261029/native_inputs.npz'


def _json(path):
    return json.loads(path.read_text())


def _json_bytes(data):
    return (json.dumps(data, indent=2, ensure_ascii=False) + '\n').encode()


def _member(archive, name, size, source):
    """Stream a file and hash the bytes that actually enter the ZIP."""
    if isinstance(name, Path):
        name = name.as_posix()
    info = ZipInfo(name, date_time=(2026, 11, 20, 0, 0, 0))
    info.create_system = 3
    info.external_attr = 0o100644 << 16
    info.file_size = size
    info.compress_type = ZIP_STORED if Path(name).suffix in COMPRESSED else ZIP_DEFLATED
    digest = hashlib.sha256()
    count = 0
    with archive.open(info, 'w') as destination:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
            destination.write(chunk)
            count += len(chunk)
    if count != size:
        raise ValueError(f'File size changed during packaging: {name}')
    return dict(path=name, bytes=size, sha256=digest.hexdigest())


def _native_archive(staging):
    """Retain the original member consulted by the consolidated data reader."""
    index = _json(ROOT / WEATHER_PROVENANCE / 'index.json')
    original = ROOT / WEATHER_PROVENANCE / index['archive']
    archive_path = staging / 'source.zip'
    with ZipFile(original) as upstream, ZipFile(archive_path, 'w') as subset:
        member = upstream.getinfo(NATIVE_CACHE)
        with upstream.open(member) as source:
            record = _member(subset, NATIVE_CACHE, member.file_size, source)
    if record['sha256'] != index['files'][NATIVE_CACHE]:
        raise ValueError('Original frozen weather cache differs')
    # The existing provenance reader verifies both the archive and its member.
    index_path = staging / 'index.json'
    index_path.write_bytes(_json_bytes(dict(
        complete=True, archive=archive_path.name, archive_sha256=sha(archive_path),
        files={NATIVE_CACHE: record['sha256']}, original_archive_sha256=index['archive_sha256'])))
    return archive_path, index_path


def _payload(staging):
    """Collect explicit submission inputs and exact dependencies from current receipts."""
    files = {}
    expected = {}
    cold_members = {'verification.json', *REVIEW_COLD_OUTPUTS}

    def add(path, digest=None, *, name=None):
        path = Path(path)
        source = path if path.is_absolute() else ROOT / path
        key = Path(name) if name else source.relative_to(ROOT)
        if source.is_relative_to(COLD) and source.name not in cold_members:
            raise ValueError(f'Cold diagnostic is outside the review scope: {source}')
        if not source.is_file() or source.is_symlink():
            raise ValueError(f'Missing or linked review file: {source}')
        if key in files and files[key] != source:
            raise ValueError(f'Duplicate review member: {key}')
        if digest:
            if key in expected and expected[key] != digest:
                raise ValueError(f'Conflicting source receipts: {key}')
            expected[key] = digest
        files[key] = source

    def add_flat(folder, skip=()):
        for path in sorted((ROOT / folder).iterdir()):
            if path.is_file() and not path.name.startswith('.') and path.name not in skip:
                add(path)

    add(REVIEW_README, name='README.md')
    for name in ('AGENTS.md', 'environment.json', 'requirements.txt', 'requirements.lock.txt',
            'requirements-weather.txt', 'data_paths.py', 'reproduce.py'):
        add(name)
    for folder in ('code', 'model', 'simulation'):
        for path in (ROOT / folder).rglob('*.py'):
            if not set(path.relative_to(ROOT).parts) & {'tests', '__pycache__'}:
                add(path)
    add_flat('code/plotting/assets/naturalearth')
    add('model/common/reference_parameters.json')
    add('model/linear_thermal/parameters.json')

    add_flat('data/phen_ob/iowa_beta_qc_20261029')
    add_flat('data/phen_ob/dwd_c2d2_iowa_qc_20261029')
    add_flat('data/other/environmental_zones')
    add_flat('data/raw/c2d2', {'c2d2_maize_processed_native.csv', 'c2d2_maize_processed_native.csv.gz'})
    add('data/other/weather_manifest.json')
    add('data/weather/README.md')
    for record in _json(ROOT / 'data/other/weather_manifest.json')['files'].values():
        add(record['path'], record['sha256'])
    for path in _native_archive(staging):
        add(path, name=WEATHER_PROVENANCE / path.name)

    for folder in (HIST, CLIMATE, WEATHER, COLD):
        receipt = folder / 'verification.json'
        add(receipt)
        proof = _json(receipt)
        if not proof.get('complete') or not proof.get('output_sha256'):
            raise ValueError(f'Incomplete review evidence: {receipt}')
        for field in ('source_sha256', 'input_sha256', 'code_sha256', 'output_sha256'):
            for name, digest in _hash_bindings(proof.get(field, {})):
                if folder == COLD and field == 'output_sha256' and Path(name).name not in REVIEW_COLD_OUTPUTS:
                    continue
                path = recorded_path(name, output_base=folder if field == 'output_sha256' else None,
                    proof_base=folder)
                add(path, digest)

    for name in ('native_criteria_counts.csv', 'target_definitions.csv.gz', 'variables.json'):
        add(EVIDENCE / 'observations' / name)
    prior_climate = TRIAL / 'climate'
    prior_proof = _json(prior_climate / 'verification.json')
    add(prior_climate / 'regional_ensemble_responses.csv',
        prior_proof['output_sha256']['regional_ensemble_responses.csv'])
    for case in design():
        linear = ROOT / 'model/linear_thermal/weights' / BASE.name / case.name
        linear_proof = _json(linear / 'model.json')
        add(linear / 'model.json')
        add(linear / linear_proof['weights'], linear_proof['weights_sha256'])
        residual = TRIAL / 'fits' / case.name
        residual_proof = _json(residual / 'complete.json')
        if not all(residual_proof.get(key) for key in (
                'complete', 'base_weights_frozen', 'source_isolation_passed')):
            raise ValueError(f'Unverified review fit: {case.name}')
        add(residual / 'complete.json')
        for name in ('bundle.pkl', 'fit_receipt.json', 'memberships.csv.gz', 'stage_schedules.npz'):
            add(residual / name, residual_proof['files'][name])

    paper = ROOT / 'paper'
    for name in ('author_affiliations.json', 'article_content.json', 'supplementary_content.json', 'figure_titles.json',
            'figure_lineage.json', 'claim_evidence.json', 'ssp_claim_evidence.json', 'references.csl.json'):
        add(paper / name)
    add(paper / 'article_content.json', _json(paper / 'claim_evidence.json')['article_content_sha256'])
    article = _json(paper / 'article_content.json')
    supplement = _json(paper / 'supplementary_content.json')
    for names in article['revision_evidence'].values():
        for name in names:
            add(EVIDENCE / name)
    for stem in REVIEW_DOCUMENTS:
        for extension in ('docx', 'pdf'):
            add(paper / f'{stem}.{extension}')
    figures = article['figure_stems'] + supplement['figure_stems']
    if (paper / 'figures/graphical_abstract_verification.json').is_file():
        figures.append('graphical_abstract')
    for stem in figures:
        for suffix in ('.png', '.xlsx', '_caption.txt', '_verification.json'):
            add(paper / 'figures' / (stem + suffix))
        proof = _json(paper / 'figures' / (stem + '_verification.json'))
        add(paper / 'figures' / (stem + '.png'), proof['figure_sha256'])
        add(paper / 'figures' / (stem + '.xlsx'), proof['plot_data_sha256'])
        for name, digest in proof['source_files'].items():
            add(recorded_path(name), digest)
    return files, expected


def build(output=OUTPUT):
    """Publish to a local path only after ZIP and SHA-256 inventory creation."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='maize-review-') as temporary:
        files, expected = _payload(Path(temporary))
        with NamedTemporaryFile(dir=output.parent, prefix=f'.{output.name}.', delete=False) as target:
            temporary_zip = Path(target.name)
        try:
            with ZipFile(temporary_zip, 'w', allowZip64=True) as archive:
                records = []
                for key, path in sorted(files.items()):
                    with path.open('rb') as source:
                        entry = _member(archive, key, path.stat().st_size, source)
                    if key in expected and entry['sha256'] != expected[key]:
                        raise ValueError(f'Changed source or evidence file: {key}')
                    records.append(entry)
                proof = dict(version=VERSION, complete=True, distribution='confidential peer review',
                    published_families=list(FAMILIES), files=records)
                manifest = _json_bytes(proof)
                _member(archive, 'review_manifest.json', len(manifest), BytesIO(manifest))
            temporary_zip.replace(output)
        finally:
            temporary_zip.unlink(missing_ok=True)
    print(json.dumps(dict(path=str(output), files=len(records), bytes=output.stat().st_size,
        sha256=sha(output)), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    build(parser.parse_args().output)
