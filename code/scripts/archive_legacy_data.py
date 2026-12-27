"""Archive historical releases, verify every byte, then remove working copies.

The default command only inventories the explicitly scoped legacy inputs.
Use --execute to create the immutable archive and perform verified removal;
use --verify-only to check the archive later without extracting any member.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[2]
DESTINATION = Path('data/other/provenance/legacy_data_20261101')
KEEP_OBSERVATIONS = {'iowa_beta_qc_20261029', 'dwd_c2d2_iowa_qc_20261029'}
KEEP_WEATHER = {'iowa_beta_qc_20261029'}
KEEP_RESULTS = {
    'iowa_beta_qc_20261029', 'iowa_calibration_scale_qc_20261029',
    'iowa_large_area_20261030', 'iowa_europe_exposure_20261031',
    'iowa_site_accuracy_20261031', 'iowa_site_diagnostics_20261031',
    'iowa_ssp_20261030', 'iowa_beta_diagnostics_20261031',
    'iowa_transformer_review_20261031', 'model_simulations',
}
OLD_OTHER = {
    'evidence', 'examples', 'example', 'graphical_abstract', 'local_example',
    'manifests', 'documentation_archive', 'temperature_zoning', 'data_manifest.json',
}


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _dump(path, value):
    temporary = path.with_suffix(path.suffix + '.partial')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


def historical_roots(root):
    """Direct shared tables and current release directories are never selected."""
    selected = []
    for category, keep in [('phen_ob', KEEP_OBSERVATIONS), ('weather', KEEP_WEATHER),
                           ('simulation_results', KEEP_RESULTS)]:
        parent = root / 'data' / category
        if parent.exists():
            selected.extend(path for path in parent.iterdir()
                            if path.is_dir() and path.name not in keep)
    parent = root / 'data/other'
    selected.extend(parent / name for name in OLD_OTHER if (parent / name).exists())
    selected.extend(root.glob('reproduction_verification*.json'))
    if (root / 'SOURCE_PROVENANCE.json').exists():
        selected.append(root / 'SOURCE_PROVENANCE.json')
    if (root / 'docs/superpowers').exists():
        selected.append(root / 'docs/superpowers')
    return sorted(set(selected))


def _known_hashes(root):
    """The frozen layout manifest binds the bytes before this cleanup."""
    path = root / 'data/other/layout_migration_20261101.json'
    if not path.exists():
        return {}
    manifest = json.loads(path.read_text())
    return {row['new']: row for row in manifest['files'] if 'archive_member' not in row}


def inventory(root):
    selected = historical_roots(root)
    files, directories = set(), set()
    for path in selected:
        if path.is_symlink():
            raise ValueError('Historical symlinks need explicit preservation: ' + str(path))
        if path.is_dir():
            directories.add(path)
            for child in path.rglob('*'):
                if child.is_symlink():
                    raise ValueError('Historical symlinks need explicit preservation: ' + str(child))
                (directories if child.is_dir() else files).add(child)
        elif path.is_file():
            files.add(path)
    return selected, sorted(files), sorted(directories)


def verify_archive(destination):
    """Check container hash, complete inventory, sizes and each member hash."""
    index = json.loads((destination / 'index.json').read_text())
    path = destination / index['archive']
    if sha(path) != index['archive_sha256']:
        raise ValueError('Historical archive SHA-256 differs')
    verified_bytes = 0
    with ZipFile(path) as archive:
        names = archive.namelist()
        expected_names = [row['archive_member'] for row in index['members'].values()]
        if len(names) != len(set(names)) or set(names) != set(expected_names):
            raise ValueError('Historical archive inventory differs')
        for relative, row in index['members'].items():
            member = row['archive_member']
            if row['original_path'] != relative or index['files'][relative] != row['sha256']:
                raise ValueError('Historical archive index differs: ' + relative)
            if archive.getinfo(member).file_size != row['size_bytes']:
                raise ValueError('Historical archive member size differs: ' + relative)
            with archive.open(member) as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            if digest != row['sha256']:
                raise ValueError('Historical archive member SHA-256 differs: ' + relative)
            verified_bytes += row['size_bytes']
    return {'all_archived_members_verified': True, 'archived_files': len(index['members']),
            'archived_original_bytes': verified_bytes, 'archive_bytes': path.stat().st_size,
            'archive_sha256': index['archive_sha256']}


def archive_legacy_data(root=ROOT, *, execute=False):
    root = Path(root).resolve()
    selected, files, directories = inventory(root)
    groups = Counter()
    for path in files:
        relative = path.relative_to(root)
        group = '/'.join(relative.parts[:2]) if relative.parts[0] == 'data' else relative.parts[0]
        groups[group] += 1
    report = {
        'selected_roots': [str(path.relative_to(root)) for path in selected],
        'selected_files': len(files), 'selected_directories': len(directories),
        'selected_bytes': sum(path.stat().st_size for path in files),
        'files_by_category': dict(sorted(groups.items())), 'executed': execute,
    }
    if not execute:
        return report
    destination = root / DESTINATION
    if (destination / 'archive.zip').exists() or (destination / 'index.json').exists():
        raise FileExistsError('An immutable historical archive already exists; use --verify-only')
    known = _known_hashes(root)
    members, recorded_verified = {}, 0
    for path in files:
        relative = str(path.relative_to(root))
        digest, size = sha(path), path.stat().st_size
        if relative in known:
            row = known[relative]
            if row['sha256'] != digest or row['bytes'] != size:
                raise ValueError('Historical file differs from recorded layout manifest: ' + relative)
            recorded_verified += 1
        members[relative] = {'original_path': relative, 'archive_member': relative,
                             'size_bytes': size, 'sha256': digest}
    destination.mkdir(parents=True, exist_ok=True)
    _dump(destination / 'selection.json', report)
    temporary = destination / 'archive.zip.partial'
    with ZipFile(temporary, 'w', compression=ZIP_DEFLATED, compresslevel=1, allowZip64=True) as archive:
        for number, path in enumerate(files, 1):
            archive.write(path, str(path.relative_to(root)))
            if number % 250 == 0:
                print(f'Archived {number}/{len(files)} files', flush=True)
    temporary.replace(destination / 'archive.zip')
    index = {
        'schema': 1, 'created_utc': datetime.now(timezone.utc).isoformat(),
        'archive': 'archive.zip', 'archive_sha256': sha(destination / 'archive.zip'),
        'path_basis': 'Original repository-relative canonical paths; no member is extracted on normal reads.',
        'files': {name: row['sha256'] for name, row in members.items()}, 'members': members,
        'original_directories': [str(path.relative_to(root)) for path in directories],
        'recorded_layout_manifest_matches': recorded_verified,
    }
    _dump(destination / 'index.json', index)
    print('Verifying archive container, inventory and every member before removal', flush=True)
    report.update(verify_archive(destination))
    # A source changed during archive creation must stop the entire removal phase.
    for path in files:
        row = members[str(path.relative_to(root))]
        if path.stat().st_size != row['size_bytes'] or sha(path) != row['sha256']:
            raise ValueError('Historical file changed while archiving: ' + str(path))
    report['sources_rechecked_before_removal'] = True
    report['recorded_layout_manifest_matches'] = recorded_verified
    _dump(destination / 'verification_before_removal.json', report)
    for path in files:
        path.unlink()
    for path in sorted(directories, key=lambda value: len(value.parts), reverse=True):
        path.rmdir()
    empty_removed = []
    for path in [root / 'data/simulation_results/model_simulations', root / 'docs']:
        if path.is_dir() and not any(path.iterdir()):
            path.rmdir()
            empty_removed.append(str(path.relative_to(root)))
    report.update(removed_files=len(files), removed_directories=len(directories),
                  additionally_removed_empty_directories=empty_removed,
                  originals_removed_after_archive_verification=True)
    _dump(destination / 'cleanup_report.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--execute', action='store_true')
    action.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    result = verify_archive(ROOT / DESTINATION) if args.verify_only else archive_legacy_data(execute=args.execute)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
