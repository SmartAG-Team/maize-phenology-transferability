"""Assemble the two-model manuscript and reproducibility files from verified evidence."""
from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
from zipfile import ZIP_DEFLATED, ZipFile

from .figures import ROOT, EVIDENCE, PUBLICATION
from .manuscript_revision import PAPER, REVISION, build_content, dump
from .verification import sha, verify_revision


def render():
    from research.iowa_beta_qc import figure_titles
    from research.iowa_beta_qc.manuscript import render_documents
    from .two_model_figures import build_all
    from .two_model_delivery import archive_superseded_metadata
    article, supplement = build_content()
    build_all()
    archive_superseded_metadata(PAPER)
    active = set(article['figure_stems'] + supplement['figure_stems'])
    for name, folder in [('publication', PUBLICATION / 'figures'), ('paper', PAPER / 'figures')]:
        for path in list(folder.glob('*')):
            match = re.match(r'^(figs?\d+)(?:\.|_)', path.name)
            if match and match[1] not in active:
                archived = ROOT / 'outputs/two_model_revision_20261113/superseded_figures' / name / path.name
                archived.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(path), str(archived))
    catalogue = {}
    for stem in article['figure_stems'] + supplement['figure_stems']:
        text = (PUBLICATION / 'figures' / (stem + '_caption.txt')).read_text()
        match = re.match(r'^Fig\.\s*S?\d+\.\s*([^.]+)\.', text)
        if match is None:
            raise ValueError('Missing short caption title: ' + stem)
        catalogue[stem] = match[1]
    figure_titles.TITLES.clear()
    figure_titles.TITLES.update(catalogue)
    for name in ('article_content.json', 'supplementary_content.json'):
        shutil.copy2(PUBLICATION / name, PAPER / name)
    result = render_documents(source=PUBLICATION, destination=PAPER, figures=PUBLICATION / 'figures',
        study_version=article['study_version'])
    companions(article)
    prepare_metadata(article, supplement)
    return result


def companions(article):
    from .two_model_delivery import companions as build_companions
    return build_companions(article, PAPER)


def prepare_metadata(article, supplement):
    from .two_model_delivery import prepare_metadata as prepare_selected_metadata
    return prepare_selected_metadata(article, supplement, PAPER)


def package_data():
    from .two_model_delivery import package_selected_data
    from .two_model_config import PLAN
    package_selected_data(PAPER)
    with ZipFile(PAPER / 'reproducibility_code.zip', 'w', ZIP_DEFLATED, compresslevel=1) as archive:
        paths = set((ROOT / 'code').rglob('*.py')) | set((ROOT / 'model').rglob('*.py')) | set((ROOT / 'simulation').rglob('*.py'))
        paths.update([ROOT / 'reproduce.py', ROOT / 'data_paths.py', ROOT / 'README.md', ROOT / 'AGENTS.md', ROOT / 'environment.json', PLAN,
            ROOT / 'docs/superpowers/plans/2026-11-16-pooled-observation-evaluation.md',
            ROOT / 'docs/superpowers/specs/2026-11-13-nature-reference-figures.md'])
        for pattern in ('requirements*.txt', 'environment*.yml', 'environment*.yaml', 'pytest.ini'):
            paths.update(ROOT.glob(pattern))
        paths.update(path for path in (ROOT / 'code/plotting/assets/naturalearth').rglob('*') if path.is_file())
        for path in sorted(paths):
            if path.is_file():
                archive.write(path, str(path.relative_to(ROOT)))
        archive.writestr('REPRODUCE_EARTHS_FUTURE.txt',
            'Publication scope: Linear thermal (T) and Residual ML (linear_MLP).\n'
            'Verify from the complete repository: PYTHONPATH=code:. python reproduce.py --verify\n'
            'Rebuild figures/manuscript: PYTHONPATH=code:. python reproduce.py --paper\n'
            'Recompute two-model evidence from saved fits: PYTHONPATH=code:. python reproduce.py --metrics\n'
            'Selected numerical outputs are in supplementary_data_1.zip and supplementary_data_2.zip.\n'
            'General imported code and prior processing modules remain for reconstruction; active publication '
            'outputs contain only the two selected models. Shared observations, weather, fitted inputs and '
            'document templates in the complete repository are required. A publication rebuild performs no new fitting.\n')
    return {name: dict(bytes=(PAPER / name).stat().st_size, sha256=sha(PAPER / name)) for name in
        ('supplementary_data_1.zip', 'supplementary_data_2.zip', 'reproducibility_code.zip')}


def update_manifests():
    records=[]
    for path in sorted(PAPER.rglob('*')):
        if path.is_file() and path.name!='bundle_manifest.json':
            records.append(dict(path=str(path.relative_to(PAPER)),bytes=path.stat().st_size,sha256=sha(path)))
    dump(PAPER/'bundle_manifest.json',dict(revision=REVISION,complete=True,files=records,external_submission=False))
    manifest_path=ROOT/'manifest.json'
    manifest=json.loads(manifest_path.read_text())
    indexed={item['path']:item for item in manifest['files']}
    for path in [*ROOT.glob('README.md'),ROOT/'AGENTS.md',ROOT/'model/README.md',ROOT/'simulation/README.md',
        ROOT/'data/other/provenance/earths_future_revision_20261101/before_revision.zip',
        ROOT/'reproduce.py',ROOT/'code/author_affiliations.py',ROOT/'docs/superpowers/plans/2026-11-13-two-model-results-plan.md',
        ROOT/'docs/superpowers/plans/2026-11-16-pooled-observation-evaluation.md',
        ROOT/'code/tests/test_pooled_observation_evaluation.py',
        ROOT/'docs/superpowers/specs/2026-11-13-nature-reference-figures.md',*PAPER.rglob('*'),
        *EVIDENCE.rglob('*'),*(ROOT/'code/research/earths_future_revision').glob('*.py'),
        *(ROOT/'code/tests').glob('test_ef_*.py'),*(ROOT/'code/tests').glob('test_three_model*.py'),*(ROOT/'code/tests').glob('test_two_model*.py'),
        *(ROOT/'code/tests').glob('test_*statistics.py'),ROOT/'code/tests/test_accuracy_exposure.py',
        ROOT/'code/tests/test_heat_partition.py',ROOT/'code/tests/test_concise_supplement_figures.py',ROOT/'code/tests/test_model_choice.py',ROOT/'code/tests/test_story_evidence.py',
        ROOT/'code/research/iowa_beta_qc/figures.py',ROOT/'code/research/iowa_beta_qc/manuscript.py',
        ROOT/'code/publication/numbered_equations.py']:
        if not path.is_file() or '__pycache__' in path.parts:continue
        key=str(path.relative_to(ROOT))
        indexed[key]=dict(path=key,bytes=path.stat().st_size,sha256=sha(path))
    manifest['files']=[value for key,value in sorted(indexed.items()) if (ROOT/key).is_file()]
    manifest['latest_publication']=dict(revision=REVISION,target_journal="Earth's Future",
        title=json.loads((PAPER/'article_content.json').read_text())['title'],published_families=['T','linear_MLP'],publication_scope_revision='two_model_revision_20261113',external_submission=False)
    dump(manifest_path,manifest)


def complete_delivery(*, archives=True):
    result = verify_revision(PAPER, EVIDENCE)
    from .two_model_audit import verify_publication
    result['selected_model_scope'] = verify_publication(PAPER)
    if archives:
        result['archives'] = package_data()
        result['selected_model_archive_audit'] = verify_publication(PAPER, archives=True)
    update_manifests()
    return result
