"""Real Word bookmarks and hyperlink fields keep visible prose unchanged."""
from zipfile import ZipFile
from docx import Document
from docx.shared import Pt
import pytest


def test_caption_bookmarks_and_cross_reference_fields_survive_save(tmp_path):
    from publication.cross_references import apply_word_references
    doc=Document()
    p=doc.add_paragraph('Results are in Fig. ')
    p.add_run('1').bold=True;p.add_run('a and Table 1; see Figs. S5–S7.')
    caption=doc.add_paragraph();caption.add_run('Fig. 1. Stage predictions.').bold=True
    caption.add_run(' Lines show sequential stages.')
    doc.add_paragraph('Table 1. Observation definitions.')
    doc.add_table(rows=2,cols=2).cell(0,0).text='Stage'
    expected=[p.text for p in doc.paragraphs]
    result=apply_word_references(doc,{'figure_1':'manuscript.docx','table_1':'manuscript.docx',
        'figure_S5':'supplementary_material.docx','figure_S7':'supplementary_material.docx'},'manuscript.docx')
    path=tmp_path/'paper.docx';doc.save(path)
    actual=Document(path)
    assert [p.text for p in actual.paragraphs]==expected
    assert result['internal_references']==2 and result['external_references']==2
    names=actual.element.xpath('//w:bookmarkStart/@w:name')
    assert set(names)=={'figure_1','table_1'}
    instructions=actual.element.xpath('//w:instrText/text()')
    assert any('REF figure_1 \\h' in s for s in instructions)
    assert any('HYPERLINK "supplementary_material.docx" \\l "figure_S5"' in s for s in instructions)
    assert all(run.font.size==Pt(8) for p in actual.paragraphs if p.text.startswith(('Fig. 1.','Table 1.')) for run in p.runs if run.text)
    assert all(run.font.size==Pt(8) for table in actual.tables for row in table.rows for cell in row.cells for p in cell.paragraphs for run in p.runs if run.text)


def test_unknown_reference_does_not_create_a_broken_hyperlink():
    from publication.cross_references import apply_word_references
    doc=Document();doc.add_paragraph('See Fig. 99.')
    with pytest.raises(ValueError,match='figure_99'):
        apply_word_references(doc,{},'manuscript.docx')


def test_caption_tail_references_keep_numeric_bookmarks_and_visible_formatting(tmp_path):
    from publication.cross_references import apply_word_references
    from docx.oxml.ns import qn
    doc=Document()
    figure=doc.add_paragraph();figure.add_run('Fig. 1. Stage predictions.').bold=True
    figure.add_run(' Compare Fig. S2 and Table 2.')
    table=doc.add_paragraph('Table 1. Observation definitions. Crosswalk in Table 2.')
    doc.add_paragraph('Table 2. Stage crosswalk.')
    expected=[p.text for p in doc.paragraphs]
    targets={'figure_1':'manuscript.docx','table_1':'manuscript.docx',
        'table_2':'manuscript.docx','figure_S2':'supplementary_material.docx'}
    result=apply_word_references(doc,targets,'manuscript.docx')
    path=tmp_path/'captions.docx';doc.save(path);actual=Document(path)
    assert result['internal_references']==2 and result['external_references']==1
    assert [p.text for p in actual.paragraphs]==expected
    bookmarked={}
    for begin in actual.element.xpath('//w:bookmarkStart'):
        values=[]
        for node in begin.itersiblings():
            if node.tag==qn('w:bookmarkEnd'):break
            values.extend(node.xpath('.//w:t/text()'))
        bookmarked[begin.get(qn('w:name'))]=''.join(values)
    assert bookmarked=={'figure_1':'1','table_1':'1','table_2':'2'}
    assert ''.join(run.text for run in actual.paragraphs[0].runs if run.bold)=='Fig. 1. Stage predictions.'
    assert all(run.font.size==Pt(8) for p in actual.paragraphs for run in p.runs if run.text)
    repeated=apply_word_references(actual,targets,'manuscript.docx')
    assert repeated['internal_references']==2 and repeated['external_references']==1
    assert [p.text for p in actual.paragraphs]==expected


def test_pdf_figure_and_table_caption_tails_create_remote_links(tmp_path):
    from PIL import Image
    import pymupdf
    from research.iowa_beta_qc.manuscript import _pdf_document
    Image.new('RGB',(200,50),'white').save(tmp_path/'fig7.png')
    (tmp_path/'fig7_caption.txt').write_text('Fig. 7. Historical heat exposure across Europe. See Fig. S2.')
    content={'title':'Caption links','author':'A. Author','affiliation':'Institute','email':'author@example.org',
        'sections':[['1. Results',['Predictions are shown in Fig. 7.']]],'references':[],
        'tables':[{'after_section':'1. Results','caption':'Table 1. Validation design. Definitions in Table S1.',
            'headers':['Setting','Purpose'],'rows':[['Spatial','Transfer']]}]}
    _pdf_document(content,'manuscript.pdf',['fig7'],tmp_path,tmp_path,lambda *args:None,
        destinations={'figure_7':'manuscript.docx','table_1':'manuscript.docx',
            'figure_S2':'supplementary_material.docx','table_S1':'supplementary_material.docx'})
    with pymupdf.open(tmp_path/'manuscript.pdf') as pdf:
        remote=[link for page in pdf for link in page.get_links() if link.get('file')]
        assert sorted(link['file'] for link in remote)==[
            'supplementary_material.pdf#figure_S2','supplementary_material.pdf#table_S1']
        for page in pdf:
            for link in page.get_links():
                if link.get('file'):
                    number='S2' if link['file'].endswith('figure_S2') else 'S1'
                    assert any(rect.intersects(link['from']) for rect in page.search_for(number))


def test_pdf_references_and_targets_keep_panel_suffixes_and_ranges():
    from publication.cross_references import pdf_reference_markup
    text='See Fig. 6a–e and Figs. S5–S7; Table 2.'
    result=pdf_reference_markup(text,{'figure_6':'manuscript.docx','figure_S5':'supplementary_material.docx',
        'figure_S7':'supplementary_material.docx','table_2':'manuscript.docx'},'manuscript.docx')
    assert '<link href="#figure_6">6</link>a–e' in result
    assert 'supplementary_material.pdf#figure_S5' in result
    assert '<link href="#table_2">2</link>' in result


def test_remote_pdf_cross_reference_uses_a_real_remote_page(tmp_path):
    import pymupdf
    from publication.cross_references import finalize_pdf_links
    main=pymupdf.open();page=main.new_page();page.insert_text((50,50),'See Fig. S1.')
    page.insert_link({'kind':pymupdf.LINK_LAUNCH,'from':pymupdf.Rect(50,40,100,55),'file':'supplementary_material.pdf#figure_S1'})
    main.save(tmp_path/'manuscript.pdf');main.close()
    si=pymupdf.open();si.new_page();si.new_page().insert_text((50,80),'Fig. S1. Observation definitions.')
    si.save(tmp_path/'supplementary_material.pdf');si.close()
    finalize_pdf_links(tmp_path,{'figure_S1':dict(file='supplementary_material.pdf',page=1,point=[50,70])})
    with pymupdf.open(tmp_path/'manuscript.pdf') as result:
        link=result[0].get_links()[0]
        assert link['kind']==pymupdf.LINK_GOTOR
        assert link['file']=='supplementary_material.pdf' and link['page']==1
        import re
        destination=result.xref_get_key(link['xref'],'A/D')[1]
        assert '/XYZ' in destination
        assert [float(x) for x in re.findall(r'-?\d+(?:\.\d+)?',destination)]==[1,50,772,0]
