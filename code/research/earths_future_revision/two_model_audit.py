"""Independent scope checks for active two-model text, workbooks and packages."""
from __future__ import annotations

import gzip
from io import BytesIO
import json
from pathlib import Path
import re
from zipfile import ZipFile

from openpyxl import load_workbook
import pymupdf as fitz
import numpy as np

from .two_model_config import FAMILIES
from .verification import sha

RETIRED = re.compile(r'\b(?:beta|nonlinear_T|residual_MLP|residual_RF|thermal_transformer|Transformer|RF)\b|'
    r'\b(?:three|four|five)[ -]models?\b|52\.4%', re.I)
REVIEW_DOCUMENTS = ('manuscript', 'supplementary_material', 'abstract', 'key_points',
    'highlights', 'plain_language_summary', 'title_page')


def _check(text, label):
    match = RETIRED.search(text)
    if match:
        raise ValueError(f'Unselected model claim in {label}: {match.group()}')


def check_content(article, supplement):
    for content in (article, supplement):
        if content.get('model_family_count') != 2 or content.get('published_families') != list(FAMILIES):
            raise ValueError('Document model scope must be exactly T and linear_MLP')
        _check(json.dumps(content, ensure_ascii=False), 'document source')
    if article['figure_stems'] != [f'fig{i}' for i in range(1, 8)]:
        raise ValueError('Two-model main text requires seven figures')
    if supplement['figure_stems'] != [f'figs{i}' for i in range(1, 6)]:
        raise ValueError('Two-model supplement requires five figures')
    if set(supplement['publication_equation_latex']) != {f'S{i}' for i in range(1, 9)}:
        raise ValueError('Eight complete supplementary equation overrides are required')
    settings = [table for table in supplement['tables']
                if table.get('headers', [None])[0] == 'Model']
    if len(settings) != 1 or len(settings[0]['rows']) != 2:
        raise ValueError('The model-settings table must contain exactly two models')
    return True


def _workbook(source, label):
    book = load_workbook(source, read_only=True, data_only=True)
    cells = 0
    try:
        for sheet in book:
            for row in sheet.iter_rows(values_only=True):
                for value in row:
                    if isinstance(value, str):
                        _check(value, label + '/' + sheet.title)
                    cells += 1
    finally:
        book.close()
    return cells


def _archive_text(text, label):
    # Provenance keys name immutable source files, not active model comparisons.
    # Keep their hashes in the package while auditing all substantive output fields.
    if label.endswith('.json'):
        def substantive(value):
            if isinstance(value, list):
                return [substantive(item) for item in value]
            if not isinstance(value, dict):
                return value
            result = {}
            for key, item in value.items():
                if key in ('source_sha256', 'input_sha256', 'code_sha256', 'checked_sha256'):
                    continue
                # Completed-fit signatures also bind all imported generic code.
                # Only filename -> SHA256 maps qualify as nested provenance.
                if (key in ('code', 'sources') and isinstance(item, dict)
                        and all(isinstance(digest, str) and re.fullmatch(r'[0-9a-f]{64}', digest)
                                for digest in item.values())):
                    continue
                result[key] = substantive(item)
            return result
        text = json.dumps(substantive(json.loads(text)), ensure_ascii=False)
    _check(text, label)


def verify_publication(paper, *, archives=False, write=True, documents=True,
        document_stems=(*REVIEW_DOCUMENTS, 'cover_letter')):
    paper = Path(paper)
    article = json.loads((paper / 'article_content.json').read_text())
    supplement = json.loads((paper / 'supplementary_content.json').read_text())
    check_content(article, supplement)
    checked, cells = {}, 0
    for path in paper.glob('*.json'):
        if path.name not in ('bundle_manifest.json', 'two_model_selection_audit.json'):
            _archive_text(path.read_text(), path.name)
            checked[path.name] = sha(path)
    if documents:
        for stem in document_stems:
            for extension in ('docx', 'pdf'):
                path = paper / f'{stem}.{extension}'
                if extension == 'docx':
                    with ZipFile(path) as archive:
                        text = archive.read('word/document.xml').decode()
                else:
                    with fitz.open(path) as document:
                        text = '\n'.join(page.get_text() for page in document)
                _check(text, path.name)
                checked[path.name] = sha(path)
    stems = article['figure_stems'] + supplement['figure_stems']
    if (paper / 'figures/graphical_abstract_verification.json').is_file():
        stems.append('graphical_abstract')
    for stem in stems:
        _check((paper / 'figures' / (stem + '_caption.txt')).read_text(), stem + ' caption')
        proof = json.loads((paper / 'figures' / (stem + '_verification.json')).read_text())
        if set(proof.get('model_colors', {})) != set(FAMILIES):
            raise ValueError('Figure metadata must contain exactly two model colors: ' + stem)
        for item in proof.get('text', []):
            _check(item['text'], stem + ' image text')
        workbook = paper / 'figures' / (stem + '.xlsx')
        cells += _workbook(workbook, stem)
        checked[str(workbook.relative_to(paper))] = sha(workbook)
    packaged = 0
    if archives:
        for name in ('supplementary_data_1.zip', 'supplementary_data_2.zip'):
            with ZipFile(paper / name) as archive:
                for path in archive.namelist():
                    if path.endswith('.csv.gz'):
                        _check(gzip.decompress(archive.read(path)).decode(), name + '/' + path)
                        packaged += 1
                    elif path.endswith(('.csv', '.json', '.txt')):
                        _archive_text(archive.read(path).decode(), name + '/' + path)
                        packaged += 1
                    elif path.endswith('.xlsx'):
                        cells += _workbook(BytesIO(archive.read(path)), name + '/' + path)
                    elif path.endswith('.npz'):
                        with np.load(BytesIO(archive.read(path)), allow_pickle=False) as arrays:
                            for key in arrays.files:
                                _check(key, name + '/' + path)
                                if arrays[key].dtype.kind in 'US' and arrays[key].size < 100000:
                                    _check(str(arrays[key].tolist()), name + '/' + path)
            checked[name] = sha(paper / name)
    result = dict(complete=True, published_families=list(FAMILIES), nonselected_models_absent=True,
        figure_bundles=len(stems), workbook_cells_checked=cells,
        archive_text_files_checked=packaged, checked_sha256=checked)
    if write:
        (paper / 'two_model_selection_audit.json').write_text(json.dumps(result, indent=2) + '\n')
    return result
