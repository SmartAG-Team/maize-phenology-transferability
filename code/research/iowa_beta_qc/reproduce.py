"""Offline reconstruction of the seventeen-stage study; no fitting or downloads."""

from data_paths import paper_directory

from data_paths import release_directory

from data_paths import dataset_file, observation_directory, weather_directory, resolve_legacy_path

from simulation.provenance import verify_recorded_hash

from pathlib import Path

import argparse

from dataclasses import asdict

import json

import os

import subprocess

import sys

import time

import pandas as pd

from PIL import Image

from . import VERSION, BETA_SOURCE_DOI

from .data import BASE, ROOT, sha

from .presentation import MAIN_FIGURES, SUPPLEMENTARY_FIGURES, PLOTTING_FIGURES

def verify_beta_release(base=BASE, *, require_analysis=True):
    """Verify actual beta fits and their inputs before reconstructing outputs."""
    from simulation.runner import experiment_design
    base = release_directory(base)
    manifest_path = (dataset_file(base, 'manifest.json'))
    manifest = json.loads(manifest_path.read_text())
    if (manifest.get('version') != VERSION or not manifest.get('complete')
            or manifest.get('thermal_response') != 'beta'
            or manifest.get('beta_source_doi') != BETA_SOURCE_DOI):
        raise ValueError('A complete beta-release dataset and beta-response provenance are required')
    verified = {str(manifest_path): sha(manifest_path)}
    for name, digest in manifest['output_sha256'].items():
        path = (dataset_file(base, name))
        if not verify_recorded_hash(path, digest):
            raise ValueError('Frozen beta input checksum differs: ' + str(path))
        verified[str(path)] = digest
    cases = experiment_design(base)
    for case in cases:
        folder = base / 'fits' / case.name
        receipt_path = folder / 'complete.json'
        if not receipt_path.is_file():
            raise ValueError('Completed beta fits are required; missing ' + case.name)
        receipt = json.loads(receipt_path.read_text())
        signature = receipt.get('signature', {})
        if (not receipt.get('complete') or receipt.get('case') != asdict(case)
                or signature.get('case') != asdict(case)
                or signature.get('version') != VERSION
                or signature.get('thermal_response') != 'beta'
                or signature.get('beta_source_doi') != BETA_SOURCE_DOI
                or signature.get('dataset_manifest_sha256') != verified[str(manifest_path)]
                or not {'code/research/iowa_beta_qc/learning.py', 'simulation/calibration.py'}.intersection(signature.get('code_sha256', {}))):
            raise ValueError('Completed fit is not a verified beta case: ' + case.name)
        for name, digest in signature['code_sha256'].items():
            path = ROOT / name
            if not verify_recorded_hash(path, digest):
                raise ValueError('Frozen beta implementation checksum differs: ' + name)
        required = {'bundle.pkl', 'fit_receipt.json', 'predictions.csv.gz',
                    'stage_schedules.npz', 'memberships.csv.gz'}
        if not required.issubset(receipt.get('files', {})):
            raise ValueError('Incomplete beta fitted-artifact inventory: ' + case.name)
        for name, digest in receipt['files'].items():
            path = folder / name
            if not path.is_file() or not verify_recorded_hash(path, digest):
                raise ValueError('Frozen beta fitted-artifact checksum differs: ' + str(path))
            verified[str(path)] = digest
        fitted = json.loads((folder / 'fit_receipt.json').read_text())
        if (not fitted.get('complete') or fitted.get('signature') != signature
                or fitted.get('bundle_sha256') != receipt['files']['bundle.pkl']):
            raise ValueError('Beta fitted-bundle provenance differs: ' + case.name)
        verified[str(receipt_path)] = sha(receipt_path)
    if require_analysis:
        summary_path = base / 'analysis/day_summary.json'
        if not summary_path.is_file():
            raise ValueError('Complete beta temporal analysis is required')
        summary = json.loads(summary_path.read_text())
        if (summary.get('version') != VERSION or not summary.get('complete')
                or summary.get('completed_cases') != len(cases)
                or summary.get('residual_baseline_response') != 'beta'):
            raise ValueError('Temporal analysis must represent the declared fitted cases')
        for name, digest in summary['output_sha256'].items():
            if not verify_recorded_hash(base / 'analysis' / name, digest):
                raise ValueError('Beta temporal analysis checksum differs: ' + name)
        verified[str(summary_path)] = sha(summary_path)
    return dict(complete=True, version=VERSION, cases=len(cases),
                verified_files=len(verified), manifest_sha256=verified[str(manifest_path)])

def compare_tables(first, second):
    names = json.loads((Path(first) / 'summary.json').read_text())['outputs']
    names = [name for name in names if name.endswith('.csv') or name.endswith('.csv.gz')]
    for name in names:
        left, right = pd.read_csv(Path(first) / name), pd.read_csv(Path(second) / name)
        from model.common.schema import FAMILIES
        if 'family' in left and 'family' in right:
            left = left[left.family.isin(FAMILIES)].reset_index(drop=True)
            right = right[right.family.isin(FAMILIES)].reset_index(drop=True)
        declared = json.loads((BASE / 'experiment_design.json').read_text())['families']
        archived_only = set(declared) - set(FAMILIES)
        def retained_columns(table):
            retired = [column for column in table if any(str(column).startswith(family + '_') for family in archived_only)]
            return table.drop(columns=retired)
        left, right = retained_columns(left), retained_columns(right)
        assert list(left.columns) == list(right.columns), (name, list(left.columns), list(right.columns))
        pd.testing.assert_frame_equal(left, right, check_dtype=False, rtol=1e-10, atol=1e-10)
    return len(names)

def compare_figures(first, second):
    stems = PLOTTING_FIGURES
    for stem in stems:
        a, b = Path(first) / (stem + '.xlsx'), Path(second) / (stem + '.xlsx')
        with pd.ExcelFile(a) as left, pd.ExcelFile(b) as right:
            assert left.sheet_names == right.sheet_names
            for name in left.sheet_names:
                if name == 'metadata':
                    continue
                if name == 'raw_data_references':
                    # Provenance paths differ between native and reproduction
                    # folders; verify each binding instead of comparing paths.
                    from .data import sha
                    for book in [left,right]:
                        for row in pd.read_excel(book,name).itertuples():
                            assert verify_recorded_hash(row.file, row.sha256)
                    continue
                pd.testing.assert_frame_equal(pd.read_excel(left, name), pd.read_excel(right, name),
                    check_dtype=False, rtol=1e-10, atol=1e-10, obj=stem + '/' + name)
        with Image.open(Path(second) / (stem + '.png')) as picture:
            assert all(abs(value - 300) < .1 for value in picture.info['dpi'])
            assert abs(picture.width / 300 * 2.54 - 19) < .02
        receipt = json.loads((Path(second) / (stem + '_verification.json')).read_text())
        assert receipt['complete'] and receipt['all_text_within_canvas']
        assert all(item['font_pt'] == 12 for item in receipt['text'])
    return len(stems)

def workspace():
    folder = ROOT / 'outputs/iowa_beta_qc_reproduction'
    folder.mkdir(parents=True, exist_ok=True)
    sources = {name: BASE / name for name in ['fits', 'input_audit', 'experiment_design.json', 'provenance']}
    from data_paths import WEATHER
    sources.update(data=observation_directory(BASE), weather=WEATHER)
    for name, source in sources.items():
        target = folder / name
        if target.is_symlink():
            if resolve_legacy_path(target.resolve()) != source.resolve():
                raise ValueError('Beta reproduction workspace points to another release: ' + name)
            if target.resolve() != source.resolve():
                target.unlink()
                target.symlink_to(os.path.relpath(source, folder), target_is_directory=source.is_dir())
        elif target.exists():
            raise ValueError('Beta reproduction source link is occupied: ' + str(target))
        else:
            target.symlink_to(os.path.relpath(source, folder), target_is_directory=source.is_dir())
    return folder

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['all','verify','metrics','figures','paper','replay','tests']:
        parser.add_argument('--' + name, action='store_true')
    args = parser.parse_args()
    started = time.monotonic()
    frozen = verify_beta_release()
    folder = workspace()
    logs = ROOT / 'outputs/logs'
    logs.mkdir(exist_ok=True)
    env = dict(os.environ, PYTHONPATH=str(ROOT / 'code') + os.pathsep + str(ROOT),
        MPLBACKEND='Agg', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    records = []

    def command(name, *arguments):
        start = time.monotonic()
        print('Running ' + name, flush=True)
        path = logs / (name + '.log')
        with path.open('w') as stream:
            result = subprocess.run([sys.executable, *map(str, arguments)], cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode:
            print(path.read_text()[-12000:], flush=True)
            raise SystemExit(result.returncode)
        records.append(dict(step=name, passed=True, seconds=time.monotonic()-start, log=str(path.relative_to(ROOT))))

    integrity = frozen['verified_files']
    active_content = ROOT / 'paper/article_content.json'
    active_version = json.loads(active_content.read_text()).get('study_version') if active_content.is_file() else None
    if (args.all or args.verify or not any(vars(args).values())) and active_version == VERSION:
        from reproduce import verify_manifest
        integrity = verify_manifest()
        if (BASE/'analysis/exposure_summary.json').exists():
            from .extension_verification import verify as verify_extensions
            records.append(dict(step='application_evidence_integrity', **verify_extensions()))
    if args.all or args.replay:
        command('iowa_beta_qc_saved_model_replay', '-m', 'simulation.validation', '--output', folder, '--report-dir', folder / 'analysis')
        command('ssp_saved_model_and_climate_verification', '-m', 'research.iowa_beta_qc.ssp_verify', '--report-dir', folder / 'analysis')
        from .extension_verification import verify as verify_extensions
        records.append(dict(step='archived_application_evidence', **verify_extensions()))
    if args.all or args.metrics or args.figures or args.paper:
        command('iowa_beta_qc_metrics', '-m', 'research.iowa_beta_qc.analysis', '--output', folder)
        command('iowa_precision_audit', '-m', 'research.iowa_beta_qc.precision_audit', '--base', folder)
        command('iowa_weather_exposure', '-m', 'research.iowa_beta_qc.exposure', '--output', folder)
        command('iowa_exposure_boundary', '-m', 'research.iowa_beta_qc.exposure_boundary', '--output', folder)
        command('iowa_insight_mechanisms', '-m', 'research.iowa_beta_qc.insight_mechanisms', '--base', folder)
        count = compare_tables(BASE / 'analysis', folder / 'analysis')
        records.append(dict(step='iowa_beta_qc_numerical_equality', passed=True, tables=count))
        command('iowa_beta_qc_independent_metrics', '-m', 'simulation.validation', '--output', folder, '--metrics-only')
    if args.all or args.figures or args.paper:
        from .published_models import configure
        configure()
        command('iowa_beta_qc_figures', '-m', 'research.iowa_beta_qc.publication_figures', '--output', folder)
        from .scientific_graphical_abstract import build as graphical_abstract
        graphical_abstract(folder)
        from .thermal_time_figure import build as thermal_time_figure
        thermal_time_figure(folder)
        from .presentation import stage
        from .large_area_publication import canonical_figures
        records.append(dict(step='large_area_verified_figure_replay', **canonical_figures(folder)))
        stage(folder, folder / 'paper')
        removed = []
        if removed:
            records.append(dict(step='iowa_beta_qc_delivered_figure_inventory', passed=True,
                                retired_generated_assets_removed=removed))
        count = compare_figures(paper_directory(BASE) / 'figures', folder / 'paper/figures')
        records.append(dict(step='iowa_beta_qc_plotting_data_equality', passed=True, figures=count))
    if args.all or args.paper:
        command('iowa_beta_qc_manuscript', '-m', 'research.iowa_beta_qc.manuscript', '--source', paper_directory(BASE),
            '--output', folder / 'paper', '--figures', folder / 'paper/figures', '--study-version', VERSION)
    if args.all or args.tests:
        command('iowa_beta_qc_scientific_tests', '-m', 'pytest', 'code/tests', 'code/research/iowa_beta_qc/tests', '-q', '--import-mode=importlib', '-p', 'no:cacheprovider')
    result = dict(complete=True, study_version=VERSION, verified_files=integrity, steps=records,
        frozen_beta_release=frozen,
        seconds=time.monotonic()-started, offline=True, model_training_performed=False,
        live_provider_acquisition_performed=False, all_seventeen_stage_models_replayed=bool(args.all or args.replay))
    (ROOT / 'outputs/iowa_beta_qc_reproduction_verification.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))

if __name__ == '__main__':
    main()
