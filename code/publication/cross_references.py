"""Caption bookmarks and genuine Word/PDF cross references for figures and tables."""
from copy import deepcopy
import html
import re

from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt

CAPTION = re.compile(r'^(?:Fig\.|Figure|Table)\s+(S?\d+)\.')
ITEM = r'S?\d+(?:[a-z](?:[–-][a-z])?)?'
REFERENCE = re.compile(r'\b(?P<kind>Figs?\.|Figures?|Tables?)\s+(?P<items>'+ITEM+r'(?:\s*(?:[–-]|,|and)\s*'+ITEM+r')*)')


def figure_key(stem):
    match = re.fullmatch(r'fig(s?)(\d+)', stem)
    if match is None:
        raise ValueError('Unknown numbered figure: '+stem)
    return 'figure_' + ('S' if match[1] else '') + match[2]


def catalogue(contents):
    result = {}
    for filename, content in contents.items():
        for stem in content.get('figure_stems', []):
            result[figure_key(stem)] = filename
        for table in content.get('tables', []):
            match = CAPTION.match(table['caption'])
            if match is None:
                raise ValueError('Numbered table caption required')
            result['table_'+match[1]] = filename
    return result


def reference_spans(text):
    for match in REFERENCE.finditer(text):
        prefix = 'table_' if match['kind'].startswith('Table') else 'figure_'
        for number in re.finditer(r'S?\d+', match['items']):
            yield match.start('items')+number.start(), match.start('items')+number.end(), prefix+number[0]


def _run(text, properties=None):
    run = OxmlElement('w:r')
    if properties is not None:
        run.append(deepcopy(properties))
    value = OxmlElement('w:t')
    value.set(qn('xml:space'), 'preserve')
    value.text = text
    run.append(value)
    return run


def _source_runs(paragraph):
    rows, position = [], 0
    for run in paragraph.runs:
        rows.append((position, position+len(run.text), run))
        position += len(run.text)
    return rows


def _fragments(rows, start, end):
    return [_run(run.text[max(start-a,0):min(end-a,b-a)], run._r.rPr)
        for a,b,run in rows if max(a,start)<min(b,end)]


def _replace_runs(paragraph, elements, *, start=0):
    for a,b,run in _source_runs(paragraph):
        if start and b<=start:continue
        if a<start:
            paragraph._p.replace(run._r,_run(run.text[:start-a],run._r.rPr))
        else:
            paragraph._p.remove(run._r)
    for element in elements:
        paragraph._p.append(element)


def _bookmark(paragraph, start, end, name, identifier):
    rows = _source_runs(paragraph)
    begin = OxmlElement('w:bookmarkStart');begin.set(qn('w:id'),str(identifier));begin.set(qn('w:name'),name)
    finish = OxmlElement('w:bookmarkEnd');finish.set(qn('w:id'),str(identifier))
    _replace_runs(paragraph, [*_fragments(rows,0,start),begin,*_fragments(rows,start,end),finish,
        *_fragments(rows,end,len(paragraph.text))])


def _field(instruction, text, properties):
    elements = []
    for kind in ['begin','instruction','separate','result','end']:
        if kind == 'result':
            run = _run(text, properties)
            props = run.find(qn('w:rPr'))
            if props is None:
                props=OxmlElement('w:rPr');run.insert(0,props)
            style=OxmlElement('w:rStyle');style.set(qn('w:val'),'Hyperlink');props.append(style)
        else:
            run=OxmlElement('w:r')
            value=OxmlElement('w:instrText' if kind=='instruction' else 'w:fldChar')
            if kind=='instruction':
                value.set(qn('xml:space'),'preserve');value.text=' '+instruction+' '
            else:value.set(qn('w:fldCharType'),kind)
            run.append(value)
        elements.append(run)
    return elements


def apply_word_references(document, destinations, filename):
    """Number-only fields preserve prose and caption labels, panels and ranges."""
    existing=set(document.element.xpath('//w:bookmarkStart/@w:name'))
    identifiers=[int(x) for x in document.element.xpath('//w:bookmarkStart/@w:id')]
    identifier=max(identifiers,default=-1)+1
    captions=[]
    for paragraph in document.paragraphs:
        match=CAPTION.match(paragraph.text)
        if match is None:continue
        key=('table_' if paragraph.text.startswith('Table') else 'figure_')+match[1]
        if destinations.get(key)!=filename:
            raise ValueError('Caption destination differs: '+key)
        if key not in existing:
            _bookmark(paragraph,*match.span(1),key,identifier)
            existing.add(key);identifier+=1
        captions.append(paragraph)
        paragraph.paragraph_format.line_spacing=1.15
        for run in paragraph.runs:run.font.size=Pt(8)
    for table in document.tables:
        for row in table.rows:
            for cell in row.cells:
                for paragraph in cell.paragraphs:
                    paragraph.paragraph_format.line_spacing=1.1
                    for run in paragraph.runs:run.font.size=Pt(8)
    for paragraph in document.paragraphs:
        if paragraph._p.xpath('.//w:fldChar'):continue
        text=paragraph.text;caption=CAPTION.match(text)
        prefix=caption.end() if caption else 0
        spans=[span for span in reference_spans(text) if span[0]>=prefix]
        if not spans:continue
        rows=_source_runs(paragraph);elements=[];position=prefix
        for start,end,key in spans:
            if key not in destinations:raise ValueError('Unresolved cross reference: '+key)
            target=destinations[key]
            if target==filename and key not in existing:raise ValueError('Missing caption bookmark: '+key)
            elements.extend(_fragments(rows,position,start))
            properties=next(run._r.rPr for a,b,run in rows if a<=start<b)
            instruction=(f'REF {key} \\h' if target==filename else f'HYPERLINK "{target}" \\l "{key}"')
            elements.extend(_field(instruction,text[start:end],properties));position=end
        elements.extend(_fragments(rows,position,len(text)))
        _replace_runs(paragraph,elements,start=prefix)
    setting=document.settings.element.find(qn('w:updateFields'))
    if setting is None:setting=OxmlElement('w:updateFields');document.settings.element.append(setting)
    setting.set(qn('w:val'),'true')
    instructions=document.element.xpath('//w:instrText/text()')
    return dict(internal_references=sum(x.strip().startswith('REF ') for x in instructions),
        external_references=sum(x.strip().startswith('HYPERLINK ') for x in instructions),
        caption_bookmarks=len(captions),table_font_pt=8,caption_font_pt=8)


def pdf_reference_markup(text, destinations, filename):
    answer=[];position=0
    for start,end,key in reference_spans(text):
        if key not in destinations:raise ValueError('Unresolved cross reference: '+key)
        target=destinations[key]
        href='#'+key if target==filename else target.removesuffix('.docx')+'.pdf#'+key
        answer.extend([html.escape(text[position:start]),f'<link href="{href}">'+html.escape(text[start:end])+'</link>'])
        position=end
    answer.append(html.escape(text[position:]))
    return ''.join(answer)


def finalize_pdf_links(directory, locations):
    """Replace cross-file placeholders with PDF GoToR page/point actions."""
    from pathlib import Path
    from urllib.parse import unquote
    import pymupdf
    result={}
    for path in sorted(Path(directory).glob('*.pdf')):
        changed=0
        temporary=path.with_name(path.name+'.tmp')
        with pymupdf.open(path) as document:
            for page in document:
                for link in page.get_links():
                    target=unquote(link.get('file',''))
                    if link['kind'] not in [pymupdf.LINK_LAUNCH,pymupdf.LINK_GOTOR] or '#' not in target:continue
                    filename,key=target.split('#',1)
                    if key not in locations or locations[key]['file']!=filename:
                        raise ValueError('Unresolved remote PDF destination: '+target)
                    location=locations[key]
                    with pymupdf.open(Path(directory)/filename) as remote:
                        point=pymupdf.Point(*location['point'])*~remote[location['page']].transformation_matrix
                    page.delete_link(link)
                    page.insert_link({'kind':pymupdf.LINK_GOTOR,'from':link['from'],'file':filename,
                        'page':location['page'],'to':point,'zoom':0})
                    changed+=1
            if changed:document.save(temporary,garbage=4,deflate=True)
        if changed:temporary.replace(path)
        result[path.name]=changed
    return result
