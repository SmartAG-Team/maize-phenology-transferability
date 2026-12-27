"""Optional diagnostic mathematics keeps native equation and definition order."""

from docx import Document

from research.iowa_beta_qc import manuscript

from research.iowa_beta_qc.equation_text import prepare_equation_content

def test_optional_diagnostic_equations_are_local_editable_and_idempotent(tmp_path):
 content=dict(title='Diagnostics',author='Author',affiliation='Institute',email='author@example.org',references=[],thermal_response='beta',
  sections=[['Supplementary equations',[]]],diagnostic_equations={
   'S9':dict(definition='Here, c and h are the interval centre and half-width in days.',latex=[r'f(c,h)=\max(|d-c|-h,0)']),
   'S10':dict(definition='Here, C is position error and D is duration error in days.',latex=[r'C=(e_s+e_e)/2'])})
 prepared=prepare_equation_content(content,supplementary=True)
 assert list(prepared['equation_definitions'])==[f'S{i}' for i in range(1,11)]
 assert prepare_equation_content(prepared,supplementary=True)==prepared
 assert manuscript.equation_latex(prepared,'S9')==content['diagnostic_equations']['S9']['latex']
 manuscript._word_document(prepared,'diagnostics.docx',[],tmp_path,tmp_path,include_abstract=False)
 doc=Document(tmp_path/'diagnostics.docx');ns={'m':'http://schemas.openxmlformats.org/officeDocument/2006/math'}
 formulas=[(i,p) for i,p in enumerate(doc.paragraphs) if p._p.findall('.//m:oMath',ns)]
 assert len(formulas)==10 and not doc.inline_shapes
 for (index,p),definition in zip(formulas,prepared['equation_definitions'].values()):
  assert doc.paragraphs[index+1].text==definition
  assert set(p._p.xpath('.//m:r/w:rPr/w:sz/@w:val'))=={'24'}
 text=''.join(formulas[-2][1]._p.xpath('.//m:t/text()'))
 assert 'A' in text and 'max' in text and '−' in text
