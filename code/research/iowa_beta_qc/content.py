"""Build formal, evidence-bound prose for the beta-response release."""

from data_paths import release_directory

from pathlib import Path

import json

from .data import BASE, ROOT, SOURCE

def previous_paper(base=BASE):
    """Locate the preserved author/reference record without changing the active paper."""
    choices = [ROOT / 'paper', release_directory(base) / 'provenance/previous_paper',
        ROOT / 'data/simulation_results/iowa_stage_20261028/paper', ROOT / 'paper']
    for path in choices:
        if (path / 'article_content.json').is_file() and (path / 'supplementary_content.json').is_file():
            return path
    raise FileNotFoundError('A preserved previous paper with author, reference and supplementary records is required')

def reference_extensions(source=SOURCE):
    """Read explicit, source-curated technical references without changing originals."""
    path = Path(source) / 'crosswalk_references.json'
    if not path.is_file():
        return []
    records = json.loads(path.read_text())
    if isinstance(records, dict):
        records = records['references']
    for record in records:
        if not all(record.get(key) for key in ['reference', 'citation', 'csl']) or not record['csl'].get('id'):
            raise ValueError('Each crosswalk reference requires reference text, citation text and an identified CSL record')
    if len({record['csl']['id'] for record in records}) != len(records):
        raise ValueError('Crosswalk reference identifiers must be unique')
    return records
