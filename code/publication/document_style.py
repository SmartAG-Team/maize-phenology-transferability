"""Formal article text, editable Word equations and a matching PDF reading copy."""

from docx.shared import Cm, Pt, Inches

from docx.enum.text import WD_TAB_ALIGNMENT

from docx.oxml import OxmlElement

from docx.oxml.ns import qn

from publication.equations import elem

TITLE='Temperature-response flexibility and environmental support improve maize phenology model transfer'

def equation(doc,number,expression):
    p=doc.add_paragraph();p.paragraph_format.keep_together=True
    sec=doc.sections[-1];width=(sec.page_width-sec.left_margin-sec.right_margin)/914400
    p.paragraph_format.tab_stops.add_tab_stop(Inches(width/2),WD_TAB_ALIGNMENT.CENTER)
    p.paragraph_format.tab_stops.add_tab_stop(Inches(width),WD_TAB_ALIGNMENT.RIGHT)
    p.add_run('\t');p._p.append(elem('oMath',*expression));p.add_run('\t('+str(number)+')')

def configure(doc):
    sec=doc.sections[0];sec.page_width=Cm(21);sec.page_height=Cm(29.7)
    sec.left_margin=sec.right_margin=Cm(2.5);sec.top_margin=sec.bottom_margin=Cm(2.2)
    for name in ['Normal','Title','Heading 1','Heading 2']:
        doc.styles[name].font.name='Times New Roman';doc.styles[name].font.size=Pt(12)
        doc.styles[name].paragraph_format.line_spacing=2
    doc.styles['Title'].font.size=Pt(16);doc.styles['Heading 1'].font.bold=True
    for border in doc.styles['Title'].element.xpath('./w:pPr/w:pBdr'):
        border.getparent().remove(border)
    doc.styles['Normal'].paragraph_format.space_after=Pt(0)
    line=OxmlElement('w:lnNumType');line.set(qn('w:countBy'),'1');line.set(qn('w:restart'),'continuous');sec._sectPr.append(line)
    doc.core_properties.author='Gang Zhao';doc.core_properties.title=TITLE
