"""Evidence integrity and scientific contracts of the two-model manuscript."""
from copy import deepcopy
from hashlib import sha256
import json

import pytest

from research.earths_future_revision import two_model_content as content
from research.earths_future_revision.two_model_config import ROOT
from research.iowa_beta_qc.equation_text import prepare_equation_content


def test_evidence_reader_rejects_changed_or_unverified_values(tmp_path):
    path = tmp_path / 'scores.csv'
    path.write_text('family,value\nT,1.0\nlinear_MLP,0.8\n')
    proof = {'complete': True, 'output_sha256': {'scores.csv': sha256(path.read_bytes()).hexdigest()}}
    (tmp_path / 'verification.json').write_text(json.dumps(proof))
    assert len(content._read(tmp_path, 'scores')) == 2
    path.write_text('family,value\nT,1.0\nlinear_MLP,0.1\n')
    with pytest.raises(ValueError, match='verified evidence'):
        content._read(tmp_path, 'scores')


def test_verified_transform_preserves_inputs_and_replaces_scientific_scope():
    article = json.loads((ROOT / 'paper/article_content.json').read_text())
    supplement = json.loads((ROOT / 'paper/supplementary_content.json').read_text())
    original_article, original_supplement = deepcopy(article), deepcopy(supplement)
    revised, supporting = content.integrate(article, supplement)
    assert article == original_article and supplement == original_supplement
    assert revised['published_families'] == ['T', 'linear_MLP']
    assert len(revised['figure_stems']) == 7 and len(supporting['figure_stems']) == 5
    assert 950 <= revised['two_model_content']['results_words'] <= 1100
    assert revised['two_model_content']['abstract_words'] < 250
    assert '52,671' in json.dumps(revised['sections'])
    result = next(p for h, p in revised['sections'] if h.startswith('3.3.'))
    assert 'date correction contributed more' in ' '.join(result)
    assert 'component-difference intervals included zero' in ' '.join(result)
    equations = supporting['publication_equation_latex']
    assert set(equations) == {f'S{i}' for i in range(1, 9)}
    assert 'f_\\psi' in ' '.join(equations['S3'])
    assert '|E_\\tau' in equations['S8'][0]
    assert 'A_s+A_d=L(s_0,d_0)-L(s_1,d_1)' in equations['S8'][-1]
    settings = next(t for t in supporting['tables'] if t['headers'][0] == 'Model')
    assert len(settings['rows']) == 2
    assert supporting['publication_equation_definitions'] == supporting['equation_definitions']
    assert supporting['sections'][-1][1] == list(supporting['publication_equation_definitions'].values())
    prepared = prepare_equation_content(supporting, supplementary=True)
    assert prepared['equation_definitions'] == supporting['equation_definitions']
    assert prepared['publication_equation_latex'] == supporting['publication_equation_latex']


def test_submission_text_preserves_record_semantics_and_units():
    article = json.loads((ROOT / 'paper/article_content.json').read_text())
    supplement = json.loads((ROOT / 'paper/supplementary_content.json').read_text())
    revised, _ = content.integrate(article, supplement)
    sections = {name: ' '.join(paragraphs) for name, paragraphs in revised['sections']}
    reference = next(text for name, text in sections.items() if name.startswith('2.8.'))
    climate = next(text for name, text in sections.items() if name.startswith('2.9.'))
    assert '494' in reference and '454' in reference and 'occupancy' in reference
    assert '4,030' in climate and '1,714' in climate and 'median' in climate
    assert '0.64–2.05' in revised['abstract'] and 'visit dates' in revised['abstract']
    assert all('SSP' not in point for point in revised['key_points'])
    assert 'maize_phenology_earths_future_review_20261120.zip' in sections['Open Research']
    assert sections['Conflict of Interest'] == 'The authors declare there are no conflicts of interest for this manuscript.'
    assert not any('AI in manuscript preparation' in name for name in sections)
    assert 'OpenAI Codex' not in '\n'.join(sections.values())
