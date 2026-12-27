"""Shorter notation keeps all four equations ordered and locally defined."""

from research.iowa_beta_qc.concise_methods import COMPACT_METRICS

from research.iowa_beta_qc.equation_text import prepare_equation_content, equation_before

from research.iowa_beta_qc.manuscript import _word_document, _pdf_document, ADDITIONAL_LATEX

from docx import Document

import pymupdf

def test_compact_metric_notation_and_relocated_calibration_sections_render(tmp_path):
    content=dict(title='Phenology methods',author='Gang Zhao',affiliation='Northwest A&F University',
        email='gang.zhao@nwafu.edu.cn',references=[],model_family_count=5,
        metric_equation_section='2.7.',metric_definition_overrides=COMPACT_METRICS,
        sections=[['2.7. Performance indicators',['MAE and bias are expressed in days.']],
            ['2.8. Calibration scale',['Regional calibration.']],
            ['2.9. Weather exposure',['Temperature exposure.']]],
        additional_equations={
            '3':dict(section='2.8.',kind='regional_calibration',latex=ADDITIONAL_LATEX['3'],
                definition='Here, δ is a regional adjustment and η is shrinkage.'),
            '4':dict(section='2.9.',kind='weather_exposure',latex=ADDITIONAL_LATEX['4'],
                definition='Here, ω is daily overlap and E is exposure in days.')})
    prepared=prepare_equation_content(content)
    assert prepare_equation_content(prepared)==prepared
    assert list(prepared['equation_definitions'])==['1','2','3','4']
    numbers=[equation_before(prepared,p) for _,ps in prepared['sections'] for p in ps]
    assert [n for n in numbers if n]==['1','2','3','4']
    _word_document(prepared,'methods.docx',[],tmp_path,tmp_path,include_abstract=False)
    _pdf_document(prepared,'methods.pdf',[],tmp_path,tmp_path,lambda *args:None)
    doc=Document(tmp_path/'methods.docx')
    ns={'m':'http://schemas.openxmlformats.org/officeDocument/2006/math'}
    found=[i for i,p in enumerate(doc.paragraphs) if p._p.findall('.//m:oMath',ns)]
    assert len(found)==4
    for i,definition in zip(found,prepared['equation_definitions'].values()):
        assert doc.paragraphs[i+1].text==definition
    with pymupdf.open(tmp_path/'methods.pdf') as pdf:
        text=' '.join(''.join(p.get_text() for p in pdf).split())
        assert all(f'({n})' in text for n in ['1','2','3','4'])
        assert 'compatible assessments' in text and 'all five models' in text
