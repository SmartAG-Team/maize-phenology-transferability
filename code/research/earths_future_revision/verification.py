"""Verify bindings between the revised article, figures and numerical evidence."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
from PIL import Image


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify_figure_bundle(folder, stem):
    folder = Path(folder)
    paths = {suffix: folder / (stem + suffix) for suffix in
        ['.png', '.xlsx', '_caption.txt', '_verification.json']}
    for path in paths.values():
        if not path.is_file():
            raise ValueError('Missing figure component: ' + str(path))
    proof = json.loads(paths['_verification.json'].read_text())
    if not proof.get('complete') or proof.get('font_pt') != 12:
        raise ValueError('Figure must have a verified 12 pt export: ' + stem)
    if sha(paths['.png']) != proof['figure_sha256']:
        raise ValueError('Changed figure image: ' + stem)
    if sha(paths['.xlsx']) != proof['plot_data_sha256']:
        raise ValueError('Changed numerical plotting workbook: ' + stem)
    for item in proof.get('text', []):
        if item['font_pt'] != 12:
            raise ValueError('Every annotation must use 12 pt: ' + stem)
        x, y, width, height = item['bounds_fraction']
        if x < -.001 or y < -.001 or x + width > 1.001 or y + height > 1.001:
            raise ValueError('Text exceeds figure canvas: ' + stem)
    with Image.open(paths['.png']) as picture:
        dpi = picture.info.get('dpi', (0, 0))
        if any(abs(value - 300) > .1 for value in dpi):
            raise ValueError('Figure must use 300 dpi: ' + stem)
        if abs(picture.width / 300 * 2.54 - 19) > .02:
            raise ValueError('Figure must retain native 19 cm width: ' + stem)
    with pd.ExcelFile(paths['.xlsx']) as book:
        numerical_sheets = [name for name in book.sheet_names if name != 'metadata']
        if not numerical_sheets:
            raise ValueError('Missing plotted numerical data: ' + stem)
    return dict(complete=True, stem=stem, numerical_sheets=numerical_sheets,
        sha256={suffix: sha(path) for suffix, path in paths.items()})


def verify_revision(paper, revision):
    paper, revision = Path(paper), Path(revision)
    article = json.loads((paper / 'article_content.json').read_text())
    supplement = json.loads((paper / 'supplementary_content.json').read_text())
    if article.get('abstract_sections'):
        raise ValueError('The revised abstract must be one paragraph')
    if len(article['abstract'].split()) >= 250:
        raise ValueError('The abstract must contain fewer than 250 words')
    points = article.get('key_points', [])
    if len(points) != 3 or any(len(text) > 140 for text in points):
        raise ValueError('Three Key Points of at most 140 characters are required')
    if not article.get('plain_language_summary') or len(article['plain_language_summary'].split()) > 200:
        raise ValueError('Plain Language Summary exceeds 200 words or is absent')
    evidence = article['revision_evidence']
    if set(evidence) != set(map(str, range(1, 8))):
        raise ValueError('All seven review issues must have evidence bindings')
    records = {}
    for issue, names in evidence.items():
        if not names:
            raise ValueError('Empty evidence binding for issue ' + issue)
        for name in names:
            path = revision / name
            if not path.is_file():
                raise ValueError('Missing evidence: ' + name)
            records[name] = sha(path)
    figures = [verify_figure_bundle(paper / 'figures', stem)
        for content in [article, supplement] for stem in content['figure_stems']]
    result = dict(complete=True, revision='earths_future_revision_20261101',
        evidence_files=records, figures=figures,
        abstract_words=len(article['abstract'].split()),
        plain_language_summary_words=len(article['plain_language_summary'].split()),
        key_point_characters=[len(text) for text in points])
    if article.get('model_family_count')==3:
        from .three_model_audit import verify_publication
        result['selected_model_scope']=verify_publication(paper,write=False)
    (paper / 'revision_verification.json').write_text(json.dumps(result, indent=2) + '\n')
    return result
