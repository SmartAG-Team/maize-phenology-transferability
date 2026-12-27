"""Publication scoping and reproducibility-path checks without rendering papers."""
import json
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import pytest

from research.earths_future_revision import two_model_delivery as delivery
from research.earths_future_revision import two_model_audit as audit
from research.earths_future_revision import reproduce
from research.earths_future_revision.two_model_content import integrate
from research.earths_future_revision.two_model_config import ROOT


def test_final_scope_uses_pair_specific_support_and_approved_figures():
    article = json.loads((ROOT / 'paper/article_content.json').read_text())
    supplement = json.loads((ROOT / 'paper/supplementary_content.json').read_text())
    article, supplement = delivery.scope_content(*integrate(article, supplement))
    assert audit.check_content(article, supplement)
    assert article['ssp_analysis']['phenology_families'] == ['T', 'linear_MLP']
    assert article['ssp_analysis']['complete_sites'] == 4030
    assert article['figure_organization']['historical_exposure_validation'] == 'fig4'
    assert article['figure_organization']['regional_windows_and_error_gain_attribution'] == 'fig5'
    assert set(article['revision_evidence']) == set('1234567')
    assert all('three_model_revision' not in path for paths in article['revision_evidence'].values() for path in paths)
    assert article['publication_model_selection']['no_new_fitting_in_publication_build']


def test_audit_rejects_unselected_workbook_values(tmp_path):
    path = tmp_path / 'figure.xlsx'
    with pd.ExcelWriter(path) as writer:
        pd.DataFrame({'family': ['T', 'linear_MLP']}).to_excel(writer, index=False)
    assert audit._workbook(path, 'figure') > 0
    with pd.ExcelWriter(path) as writer:
        pd.DataFrame({'family': ['T', 'nonlinear_T']}).to_excel(writer, index=False)
    with pytest.raises(ValueError, match='Unselected model'):
        audit._workbook(path, 'figure')


def test_scope_audit_checks_model_settings_when_a_validation_table_follows():
    article = json.loads((ROOT / 'paper/article_content.json').read_text())
    supplement = json.loads((ROOT / 'paper/supplementary_content.json').read_text())
    settings = next(t for t in supplement['tables'] if t['headers'][0] == 'Model')
    settings['rows'].append(['Additional model', 'Must not enter this publication'])
    with pytest.raises(ValueError, match='exactly two models'):
        audit.check_content(article, supplement)


def test_provenance_hash_paths_are_separate_from_model_claims():
    audit._archive_text(json.dumps({'source_sha256': {'model/nonlinear_T/old.pkl': 'abc'},
        'families': ['T', 'linear_MLP']}), 'verification.json')
    with pytest.raises(ValueError, match='Unselected model'):
        audit._archive_text(json.dumps({'families': ['T', 'nonlinear_T']}), 'verification.json')


def test_nested_training_receipts_keep_code_provenance_but_reject_model_claims():
    audit._archive_text(json.dumps({'signature': {'code': {'model/transformer/model.py': 'a'*64},
        'family': 'linear_MLP'}}), 'fit_receipt.json')
    with pytest.raises(ValueError, match='Unselected model'):
        audit._archive_text(json.dumps({'signature': {'code': {'family': 'Transformer'}}}), 'fit_receipt.json')


def test_recorded_paths_accept_proof_local_and_repository_relative_names(tmp_path, monkeypatch):
    monkeypatch.setattr(reproduce, 'ROOT', tmp_path)
    proof = tmp_path / 'data/evidence';proof.mkdir(parents=True)
    local = proof / 'scores.csv';local.write_text('score\n1\n')
    source = tmp_path / 'code/source.py';source.parent.mkdir();source.write_text('pass\n')
    assert reproduce.recorded_path('scores.csv', output_base=proof) == local
    assert reproduce.recorded_path('scores.csv', proof_base=proof) == local
    assert reproduce.recorded_path('code/source.py', output_base=proof) == source
    assert reproduce.recorded_path('/prior/location/code/source.py') == source
    assert reproduce.recorded_path('/prior/location/data_paths.py') == tmp_path / 'data_paths.py'
    assert list(reproduce._hash_bindings([{'filename': 'scores.csv', 'sha256': 'abc'}])) == [('scores.csv', 'abc')]


def test_recorded_path_uses_extraction_when_author_file_still_exists(tmp_path, monkeypatch):
    extracted = tmp_path / 'review'
    author_file = tmp_path / 'author' / 'data' / 'example.csv'
    author_file.parent.mkdir(parents=True)
    author_file.write_text('original')
    monkeypatch.setattr(reproduce, 'ROOT', extracted)
    assert reproduce.recorded_path(author_file) == extracted / 'data' / 'example.csv'


def test_data_packages_include_only_selected_outputs_and_explicit_fits(tmp_path, monkeypatch):
    monkeypatch.setattr(delivery, 'ROOT', tmp_path)
    evidence = tmp_path / 'data/results'
    history = evidence / 'selected/historical';history.mkdir(parents=True)
    climate = evidence / 'selected/climate';climate.mkdir(parents=True)
    (history / 'scores.csv').write_text('family,value\nT,1\nlinear_MLP,0.8\n')
    (climate / 'scores.csv').write_text('family,value\nT,1\nlinear_MLP,2\n')
    criteria = evidence / 'observations';criteria.mkdir()
    (criteria / 'native_criteria_counts.csv').write_text('criterion,count\nflowering,1\n')
    fitted = tmp_path / 'data/trial/fits/random_f0/bundle.pkl';fitted.parent.mkdir(parents=True)
    fitted.write_bytes(b'fixture')
    paper = tmp_path / 'paper';(paper / 'figures').mkdir(parents=True)
    for name in ('article_content.json', 'supplementary_content.json', 'revision_verification.json'):
        (paper / name).write_text('{}')
    for name, value in (('HIST', history), ('CLIMATE', climate), ('EVIDENCE', evidence)):
        monkeypatch.setattr(delivery, name, value)
    yield_folder = evidence / 'selected/yield'
    yield_folder.mkdir()
    for name in (*delivery.YIELD_FILES, 'verification.json'):
        (yield_folder / name).write_text('fixture')
    monkeypatch.setattr(delivery, 'YIELD', yield_folder)
    monkeypatch.setattr(delivery, 'selected_fit_files', lambda: [fitted])
    result = delivery.package_selected_data(paper)
    assert len(result) == 2
    with ZipFile(paper / 'supplementary_data_1.zip') as archive:
        assert str(fitted.relative_to(tmp_path)) in archive.namelist()
        assert all('selected/climate' not in name for name in archive.namelist())
    with ZipFile(paper / 'supplementary_data_2.zip') as archive:
        assert 'article_content.json' in archive.namelist()
        assert 'data/results/selected/yield/ensemble_results.csv' in archive.namelist()
        assert all('data/trial' not in name for name in archive.namelist())
