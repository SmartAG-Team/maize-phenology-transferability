"""Section-local calibration/exposure mathematics in editable and vector form."""

from copy import deepcopy

import json

from docx import Document

import pymupdf

from research.iowa_beta_qc import VERSION, manuscript

from research.iowa_beta_qc.equation_text import prepare_equation_content

REGIONAL_LATEX = [
    r'a_{zg}=\mathrm{clip}[\log(\Delta\theta_{\mathrm{pool},g})+\delta_{zg},-7,10]',
    r'\theta_{z,h}=\sum_{g=1}^{h}\exp(a_{zg})',
    r'\mathcal{L}_{\mathrm{reg}}=\mathcal{L}_{\mathrm{mixed}}+\frac{\eta}{17Z_a}\sum_{z\in\mathcal{Z}_a}\sum_{g=1}^{17}\delta_{zg}^{2}',
]

EXPOSURE_LATEX = [
    r'\omega_q(a,b)=\max[0,\min(q+1,b)-\max(q,a)]',
    r'E_\tau(a,b)=\sum_{q=0}^{H-1}\omega_q(a,b)\mathbf{1}(T_{\max,q}\geq\tau)',
]

def content_fixture():
    return dict(study_version=VERSION, title='Additional method equations', author='Gang Zhao',
        affiliation='Northwest A&F University', email='gang.zhao@nwafu.edu.cn',
        abstract='Regional calibration and weather exposure are evaluated on held-out records.',
        keywords='calibration; exposure', references=[], thermal_response='beta', model_family_count=7,
        metric_equation_section='2.7.', sections=[
            ['2.7. Performance indicators', ['Metric introduction.', 'Metric uncertainty.']],
            ['2.9. Regional calibration', ['Regional introduction.', 'Regional validation.']],
            ['2.10. Weather exposure', ['Exposure introduction.', 'Exposure uncertainty.']],
        ], additional_equations={
            '3': dict(section='2.9.', kind='regional_calibration', latex=REGIONAL_LATEX,
                definition='Here, δ is a source-zone adjustment and η is the penalty; unsupported zones retain pooled thresholds. The visit loss uses original assessment precision.'),
            '4': dict(section='2.10.', kind='weather_exposure', latex=EXPOSURE_LATEX,
                definition='Here, a and b are flowering and milk days after sowing; q indexes weather days, H is their number, Tmax is in °C, τ is a temperature threshold and Eτ is exposure in days.'),
        })

def test_extra_equations_follow_their_own_section_introductions_and_preserve_input():
    original = content_fixture()
    frozen = deepcopy(original)
    prepared = prepare_equation_content(original)
    assert original == frozen
    assert list(prepared['equation_definitions']) == ['1', '2', '3', '4']
    sections = {label.split()[0]: paragraphs for label, paragraphs in prepared['sections']}
    assert sections['2.7.'][1:3] == [prepared['equation_definitions']['1'], prepared['equation_definitions']['2']]
    assert sections['2.9.'] == ['Regional introduction.', prepared['equation_definitions']['3'], 'Regional validation.']
    assert sections['2.10.'] == ['Exposure introduction.', prepared['equation_definitions']['4'], 'Exposure uncertainty.']
    assert 'visit' not in json.dumps(prepared).lower()
    assert 'all seven model families' in prepared['equation_definitions']['2']
    assert prepare_equation_content(prepared) == prepared

def test_changed_extra_definition_replaces_old_text_without_duplicate_or_misplaced_formula():
    prepared = prepare_equation_content(content_fixture())
    old = prepared['additional_equations']['3']['definition']
    prepared['additional_equations']['3']['definition'] = 'Here, regional gaps are ordered and unsupported source zones retain the pooled model.'
    updated = prepare_equation_content(prepared)
    text = [p for _, paragraphs in updated['sections'] for p in paragraphs]
    assert old not in text
    assert text.count(updated['equation_definitions']['3']) == 1
    assert updated['sections'][1][1][1] == updated['equation_definitions']['3']

def test_metadata_latex_is_used_without_changing_existing_metric_or_si_formula_profiles():
    content = content_fixture()
    assert manuscript.equation_latex(content, '3') == REGIONAL_LATEX
    assert manuscript.equation_latex(content, '4') == EXPOSURE_LATEX
    assert manuscript.equation_latex(content, '1') == [r'\mathrm{MAE}=\frac{1}{N}\sum_{i=1}^{N}|e_i|']
    assert manuscript.equation_latex(content, 'S3') == manuscript.BETA_LATEX
    supplement = prepare_equation_content(dict(content, sections=[['Supplementary equations', []]]), supplementary=True)
    assert list(supplement['equation_definitions']) == ['S1', 'S2', 'S3', 'S4', 'S5', 'S6', 'S7', 'S8']
    assert len(supplement['sections'][0][1]) == 8

def test_four_main_equations_are_editable_12_point_native_math_with_local_definitions(tmp_path):
    content = prepare_equation_content(content_fixture())
    manuscript._word_document(content, 'additional.docx', [], tmp_path, tmp_path, include_abstract=False)
    doc = Document(tmp_path / 'additional.docx')
    ns = {'m': 'http://schemas.openxmlformats.org/officeDocument/2006/math'}
    formulas = [(i, p) for i, p in enumerate(doc.paragraphs) if p._p.findall('.//m:oMath', ns)]
    assert len(formulas) == 4
    for number, (index, paragraph) in zip(['1', '2', '3', '4'], formulas):
        assert doc.paragraphs[index + 1].text == content['equation_definitions'][number]
        assert set(paragraph._p.xpath('.//m:r/w:rPr/w:sz/@w:val')) == {'24'}
    regional, exposure = formulas[2][1], formulas[3][1]
    assert len(regional._p.findall('.//m:eqArr/m:e', ns)) == 3
    assert len(exposure._p.findall('.//m:eqArr/m:e', ns)) == 2
    rtext = ''.join(regional._p.xpath('.//m:t/text()'))
    etext = ''.join(exposure._p.xpath('.//m:t/text()'))
    assert 'clip' in rtext and '−7, 10' in rtext and 'δ' in rtext and 'η' in rtext
    assert 'ω' in etext and 'Tmax' in etext and 'H−1' in etext and '≥ τ' in etext
    assert not doc.inline_shapes

def test_extra_equations_export_as_vector_math_and_keep_number_definition_order(tmp_path):
    content = prepare_equation_content(content_fixture())
    regions = {}
    manuscript._pdf_document(content, 'additional.pdf', [], tmp_path, tmp_path,
        lambda path, values: regions.update(values))
    with pymupdf.open(tmp_path / 'additional.pdf') as pdf:
        assert not any(page.get_images() for page in pdf)
        tags = []
        for page in pdf:
            text = page.get_text()
            assert '\x00' not in text and 'visit' not in text.lower()
            for block in page.get_text('dict')['blocks']:
                for line in block.get('lines', []):
                    for span in line['spans']:
                        if span['bbox'][0] > 490 and span['text'] in ['(1)', '(2)', '(3)', '(4)']:
                            tags.append((span['text'], page.number, span['bbox']))
        assert [tag for tag, _, _ in tags] == ['(1)', '(2)', '(3)', '(4)']
        for tag, page_number, bounds in tags:
            tagbox = pymupdf.Rect(bounds)
            region = next(pymupdf.Rect(r) for r in regions[page_number + 1]
                if pymupdf.Rect(r).contains((tagbox.x0, (tagbox.y0 + tagbox.y1)/2)))
            lines = [line for block in pdf[page_number].get_text('dict')['blocks']
                for line in block.get('lines', []) if line['bbox'][1] > region.y1 and line['bbox'][0] < 100]
            first = min(lines, key=lambda line: line['bbox'][1])
            first_text = ''.join(span['text'] for span in first['spans'])
            assert first_text.startswith(content['equation_definitions'][tag[1:-1]][:40])

def test_document_verification_counts_metadata_equations_in_isolated_release(tmp_path, monkeypatch):
    source, output = tmp_path / 'source', tmp_path / 'rendered'
    source.mkdir()
    (source / 'figures').mkdir()
    main = content_fixture()
    supplement = dict(main, sections=[['Supplementary equations', []]])
    (source / 'article_content.json').write_text(json.dumps(main))
    (source / 'supplementary_content.json').write_text(json.dumps(supplement))
    monkeypatch.setattr(manuscript, 'MAIN_FIGURES', [])
    monkeypatch.setattr(manuscript, 'SUPPLEMENTARY_FIGURES', [])
    result = manuscript.render_documents(source=source, destination=output)
    assert result['complete']
    assert [row['editable_equations'] for row in result['documents']] == [4, 8]
    assert all(row['equation_base_font_size_pt'] == 12 for row in result['documents'])
    assert all(row['pdf_equations'] == 'vector glyphs and rules' for row in result['documents'])
