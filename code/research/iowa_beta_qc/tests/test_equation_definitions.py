"""Check scientific notation and definitions at the point of use in both formats."""

from docx import Document

import pymupdf

from research.iowa_beta_qc import manuscript

def test_metric_equations_define_signed_errors_immediately():
    document = Document()
    manuscript.editable_metric_equations(document)
    ns = {'m': 'http://schemas.openxmlformats.org/officeDocument/2006/math'}
    paragraphs = document.paragraphs
    math_indices = [i for i, p in enumerate(paragraphs) if p._p.findall('.//m:oMath', ns)]
    assert len(math_indices) == 2
    for index in math_indices:
        assert index + 1 < len(paragraphs), 'Each equation needs an immediately following definition'
        text = paragraphs[index + 1].text
        assert 'N' in text and 'eᵢ' in text and 'days' in text
    assert 'DWD' in paragraphs[math_indices[0] + 1].text
    assert 'C2D2' in paragraphs[math_indices[0] + 1].text
    assert 'positive' in paragraphs[math_indices[1] + 1].text.lower()

def test_supplementary_equations_interleave_definitions():
    document = Document()
    manuscript.editable_equations(document)
    ns = {'m': 'http://schemas.openxmlformats.org/officeDocument/2006/math'}
    paragraphs = document.paragraphs
    math_indices = [i for i, p in enumerate(paragraphs) if p._p.findall('.//m:oMath', ns)]
    assert len(math_indices) == 8
    for number, index in enumerate(math_indices, 1):
        assert index + 1 < len(paragraphs), f'S{number} needs its own immediate definition'
        assert not paragraphs[index + 1]._p.findall('.//m:oMath', ns)
        assert paragraphs[index + 1].text.strip()
    text = '\n'.join(p.text for p in paragraphs)
    for phrase in ['0–366', 'source-specific', 'dimensionless', '0.25', 'right-censored']:
        assert phrase in text

def test_thermal_and_interval_notation_match_saved_implementations():
    assert manuscript.METRIC_LATEX == [
        [r'\mathrm{MAE}=\frac{1}{N}\sum_{i=1}^{N}|e_i|'],
        [r'\mathrm{Bias}=\frac{1}{N}\sum_{i=1}^{N}e_i'],
    ]
    latex = '\n'.join(row for formula in manuscript.LATEX for row in formula)
    assert r'\rho' in latex and r's_{\mathrm{day}}' in latex
    assert r'\ell_i' in latex and r'c_j' in latex
    assert '22' in latex and r'^\alpha' in latex
    assert 'K_D' in latex and 'K_V' in latex
    assert r'\varepsilon' in latex

def test_beta_profile_uses_verified_beta_kernel_and_configured_model_count():
    from research.iowa_beta_qc.equation_text import prepare_equation_content
    main = dict(sections=[['2.8. Performance indicators', ['Metric introduction.', 'Uncertainty.']]],
                thermal_response='beta', model_family_count=7)
    prepared = prepare_equation_content(main)
    assert 'all seven' in prepared['equation_definitions']['2']
    assert prepare_equation_content(prepared) == prepared
    supplement = dict(sections=[['Supplementary equations', []]], thermal_response='beta')
    prepared = prepare_equation_content(supplement, supplementary=True)
    definition = prepared['equation_definitions']['S3']
    assert 'Yin et al., 1995' in definition and 'κ' in definition
    assert 'weighted median' not in definition.lower().split('jointly')[0]
    rows = manuscript.equation_latex(prepared, 'S3')
    assert r'\kappa' in ''.join(rows) and r'\frac{44-T}{14}' in ''.join(rows)

def test_native_word_and_vector_pdf_keep_each_definition_at_its_equation(tmp_path):
    from research.iowa_beta_qc.equation_text import prepare_equation_content
    common = dict(title='Equation rendering verification', author='Gang Zhao', affiliation='Northwest A&F University',
                  email='gang.zhao@nwafu.edu.cn', references=[], thermal_response='beta', model_family_count=7)
    formulas = []
    for name, sections, supplementary in [
        ('main', [['2.8. Performance indicators', ['Metric introduction.', 'Uncertainty follows the metrics.']]], False),
        ('supplement', [['Supplementary equations', []]], True),
    ]:
        content = prepare_equation_content(dict(common, sections=sections), supplementary=supplementary)
        manuscript._word_document(content, name + '.docx', [], tmp_path, tmp_path, include_abstract=False)
        equation_regions = {}
        def capture_regions(path, regions):
            equation_regions.update(regions)
        manuscript._pdf_document(content, name + '.pdf', [], tmp_path, tmp_path, capture_regions)
        document = Document(tmp_path / (name + '.docx'))
        ns = {'m': 'http://schemas.openxmlformats.org/officeDocument/2006/math',
              'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
        paragraphs = document.paragraphs
        definitions = iter(content['equation_definitions'].values())
        for index, paragraph in enumerate(paragraphs):
            if paragraph._p.findall('.//m:oMath', ns):
                formulas.append(paragraph)
                assert paragraphs[index + 1].text == next(definitions)
                sizes = paragraph._p.xpath('.//m:r/w:rPr/w:sz/@w:val')
                assert sizes and set(sizes) == {'24'}
        if not supplementary:
            first_formula = next(i for i, p in enumerate(paragraphs) if p._p.findall('.//m:oMath', ns))
            later = next(i for i, p in enumerate(paragraphs) if p.text == 'Uncertainty follows the metrics.')
            assert first_formula < later
        with pymupdf.open(tmp_path / (name + '.pdf')) as pdf:
            text = ''.join(page.get_text() for page in pdf)
            assert '\x00' not in text
            assert not any(page.get_images() for page in pdf), 'Equations must remain vector text and rules'
            tag_spans = [(page.number, span) for page in pdf for block in page.get_text('dict')['blocks'] if 'lines' in block
                         for line in block['lines'] for span in line['spans']
                         if span['bbox'][0] > 490 and span['text'].startswith('(')]
            assert [span['text'] for _, span in tag_spans] == ['(' + number + ')' for number in content['equation_definitions']]
            for (page_number, span), definition in zip(tag_spans, content['equation_definitions'].values()):
                # Page geometry separates actual equation tags from prose cross-references.
                tag = pymupdf.Rect(span['bbox'])
                regions = [pymupdf.Rect(rect) for rect in equation_regions[page_number + 1]]
                region = next(rect for rect in regions if rect.contains((tag.x0, (tag.y0 + tag.y1) / 2)))
                lines = [line for block in pdf[page_number].get_text('dict')['blocks'] if 'lines' in block
                         for line in block['lines'] if line['bbox'][1] > region.y1 and line['bbox'][0] < 100]
                first = min(lines, key=lambda line: line['bbox'][1])
                assert ''.join(item['text'] for item in first['spans']).startswith(definition[:40])
    assert len(formulas) == 10
