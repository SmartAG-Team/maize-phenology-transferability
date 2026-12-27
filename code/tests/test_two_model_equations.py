"""Real editable math and vector output for the selected two-model profile."""
from zipfile import ZipFile
from lxml import etree
from docx import Document
from docx.oxml.ns import qn
import pytest


def _content():
    from research.earths_future_revision.two_model_content import _equations
    content=dict(title='Two-model equation fixture',author='A. Author',affiliation='Institute',email='author@example.org',
        sections=[],references=[],model_family_count=2)
    _equations(content)
    content['sections']=[['Supplementary equations',list(content['equation_definitions'].values())]]
    return content


def test_word_document_routes_eight_overrides_to_native_two_model_math(tmp_path):
    from research.iowa_beta_qc.manuscript import _word_document
    content=_content()
    _word_document(content,'equations.docx',[],tmp_path,tmp_path,include_abstract=False)
    with ZipFile(tmp_path/'equations.docx') as package:
        root=etree.fromstring(package.read('word/document.xml'))
    namespaces=dict(m='http://schemas.openxmlformats.org/officeDocument/2006/math',
        w='http://schemas.openxmlformats.org/wordprocessingml/2006/main')
    formulas=root.xpath('//m:oMath',namespaces=namespaces)
    assert len(formulas)==8
    texts=[''.join(formula.xpath('.//m:t/text()',namespaces=namespaces)) for formula in formulas]
    assert 'δ' in texts[2] and 'ψ' in texts[2] and 'μ' in texts[2] and 'σ' in texts[2]
    assert 'A' in texts[7] and 'recorded' in texts[7] and 'L(s' in texts[7]
    assert all(symbol not in ''.join(texts) for symbol in ['α','β','κ','ρ','w(x)','MLP +'])
    rows=[len(formula.xpath('.//m:eqArr/m:e',namespaces=namespaces)) for formula in formulas]
    assert rows==[0,6,2,2,3,2,0,4]
    # Date interpolation, likelihood range, and symmetric components are real
    # editable fractions/n-ary operators, with no raster equation fallback.
    assert len(formulas[1].xpath('.//m:f',namespaces=namespaces))==3
    assert len(formulas[3].xpath('.//m:nary',namespaces=namespaces))==3
    assert len(formulas[7].xpath('.//m:f',namespaces=namespaces))==2
    assert not root.xpath('//w:drawing',namespaces=namespaces)
    assert set(root.xpath('//m:r/w:rPr/w:sz/@w:val',namespaces=namespaces))=={'24'}
    definitions=[p.text for p in Document(tmp_path/'equations.docx').paragraphs]
    assert all(text in definitions for text in content['publication_equation_definitions'].values())


def test_native_residual_and_attribution_indices_encode_correct_branches():
    from research.earths_future_revision.two_model_equations import expression
    residual=expression('S3')[0]
    # Cumulative maximum reaches g<=h and applies the frozen T base to g.
    text=''.join(node.text or '' for node in residual.iter(qn('m:t')))
    assert '1≤g≤h' in text and 'i,g' in text and 'M' in text and 'T' in text
    attribution=expression('S8')[0]
    rows=attribution.findall(qn('m:e'))
    assert len(rows)==4
    rowtexts=[''.join(node.text or '' for node in row.iter(qn('m:t'))) for row in rows]
    fractions=[row.find('.//'+qn('m:f')) for row in rows[1:3]]
    numerators=[''.join(node.text or '' for node in f.find(qn('m:num')).iter(qn('m:t'))) for f in fractions]
    assert numerators==['L(s0,d0) − L(s1,d0) + L(s0,d1) − L(s1,d1)',
        'L(s0,d0) − L(s0,d1) + L(s1,d0) − L(s1,d1)']
    assert 's0,d0' in rowtexts[-1] and 's1,d1' in rowtexts[-1]


def test_pdf_s2_override_keeps_all_six_linear_arrival_rows(tmp_path):
    from publication.numbered_equations import pdf_equation,CasesEquation
    from publication.equation_layout import Equation
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import SimpleDocTemplate
    from matplotlib.font_manager import findfont
    import pymupdf
    rows=_content()['publication_equation_latex']['S2']
    formula=pdf_equation(rows,'S2',publication_override=True)
    assert type(formula) is Equation and len(formula.rows)==6
    assert isinstance(pdf_equation(rows,'S2'),CasesEquation)
    pdfmetrics.registerFont(TTFont('Article',findfont('DejaVu Serif')))
    path=tmp_path/'linear-arrival.pdf';SimpleDocTemplate(str(path)).build([formula])
    with pymupdf.open(path) as document:
        text=''.join(page.get_text() for page in document)
    assert 'crossing' in text and 'found' in text and 'fit' in text
    assert text.count('otherwise')==2 and '(S2)' in text


def test_default_native_callers_preserve_legacy_source_mapping():
    from research.iowa_beta_qc.manuscript import editable_equation
    doc=Document();editable_equation(doc,'S6',definition=False)
    assert 'w(x)' in ''.join(doc.element.xpath('//m:t/text()'))


def test_pdf_document_passes_publication_override_to_numbered_renderer(tmp_path):
    from research.iowa_beta_qc.manuscript import _pdf_document
    import pymupdf
    content=_content()
    definition=content['equation_definitions']['S2']
    content['equation_definitions']={'S2':definition}
    content['sections']=[['Linear arrival equation',[definition]]]
    _pdf_document(content,'s2-snippet.pdf',[],tmp_path,tmp_path,lambda *args:None)
    with pymupdf.open(tmp_path/'s2-snippet.pdf') as document:
        text=''.join(page.get_text() for page in document)
    assert 'crossing' in text and 'found' in text and 'fit' in text and '(S2)' in text
