"""Render the all-stage study with editable equations and native-size figures."""

from data_paths import paper_directory, resolve_legacy_path

from data_paths import release_directory

from pathlib import Path

from zipfile import ZipFile

import argparse

import hashlib

import re

import json

import shutil

from docx import Document

from lxml import etree

from PIL import Image

import pymupdf

from . import VERSION

from .figure_titles import TITLES, caption_parts, caption_text, caption_markup
from publication.cross_references import catalogue, figure_key, apply_word_references, pdf_reference_markup, finalize_pdf_links

from publication.numbered_equations import word_equation, cases, pdf_equation

from publication import document_elements as article

from publication.layout_verification import normalized

from publication.layout import figure_placements

from publication.equations import run, elem, sub, sup, frac, hat, summation, delimiter

from manuscript_line_numbers import pdf_body_text, add_pdf_line_numbers, NUMBER_RIGHT, NUMBER_BOUNDARY, NUMBER_FONT_SIZE, pdf_text_lines, _is_number, _is_footer, _line_text

ROOT = Path(__file__).resolve().parents[3]

MAIN_FIGURES = [f'fig{i}' for i in range(1, 13)]

SUPPLEMENTARY_FIGURES = [f'figs{i}' for i in range(1, 4)]

from .equation_text import SUPPLEMENTARY_DEFINITIONS, metric_definition, supplementary_definition, prepare_equation_content, equation_before

EQUATION_KEY = ' '.join(SUPPLEMENTARY_DEFINITIONS.values())

EQUATIONS = [f'({number})' for number in SUPPLEMENTARY_DEFINITIONS]

def caption_figure(path, raw, style, *, destinations=None, filename='manuscript.docx'):
    item = article.InlineFigure(path, caption_text(Path(path).stem, raw), style)
    title,description=caption_parts(Path(path).stem,raw)
    markup=caption_markup(Path(path).stem,raw) if destinations is None else (
        ('<b>'+article.html.escape(title)+'</b> ' if title else '')+
        pdf_reference_markup(description,destinations,filename))
    item.caption = article.Paragraph('<a name="'+figure_key(Path(path).stem)+'"/>'+markup, style)
    return item

METRIC_LATEX = [
    [r'\mathrm{MAE}=\frac{1}{N}\sum_{i=1}^{N}|e_i|'],
    [r'\mathrm{Bias}=\frac{1}{N}\sum_{i=1}^{N}e_i'],
]

LATEX = [
    [r'\mathrm{MAT}=\frac{1}{30}\sum_{a=1981}^{2010}\frac{1}{N_a}\sum_{q=1}^{N_a}\frac{T_{\min,a,q}+T_{\max,a,q}}{2}'],
    [r'r(T)=T-8\quad (8\leq T\leq30)', r'r(T)=\frac{22(44-T)}{14}\quad(30<T<44)', r'r(T)=0\quad\mathrm{otherwise}'],
    [r'r_\alpha(T)=22\left[\frac{r(T)}{22}\right]^\alpha,\quad C(d)=\sum_{q=0}^{d}r_\alpha(T_q)',
     r'\hat t_h=\mathrm{first\ interpolated\ crossing\ of}\ \theta_h'],
    [r'\mathcal{L}=\frac{1}{10\ \mathrm{days}}\sum_i w_i|\hat t_{i,h_i}-t_i|',
     r'\qquad-\lambda\sum_jv_j\log\max[p_{c_j}(d_j),\varepsilon]+\mathcal{R}'],
    [r'\tau_h=\max_{1\leq g\leq h}\hat t_g,\quad a_h(d)=\sigma\left(\frac{d-\tau_h}{s_{\mathrm{day}}}\right)',
     r'\widetilde p_0=1-a_1,\quad\widetilde p_k=a_k-a_{k+1}\ (1\leq k<17),\quad\widetilde p_{17}=a_{17}',
     r'p_k(d)=\frac{\max[\widetilde p_k(d),\varepsilon]}{\sum_{b=0}^{17}\max[\widetilde p_b(d),\varepsilon]}'],
    [r'\hat t_h=w(x)\hat t_{h,\mathrm{MLP}}+[1-w(x)]\hat t_{h,\mathrm{NL}}',
     r'w(x)=\min\left(1,\frac{\rho}{\max[\delta(x),10^{-12}]}\right)^2'],
    [r'w_i=\frac{1}{K_D S_{D,h_i}Y_{D,\ell_i,h_i}N_{D,\ell_i,a_i,h_i}},\quad\sum_iw_i=1',
     r'v_j=\frac{1}{K_V S_{V,c_j}Y_{V,\ell_j,c_j}N_{V,\ell_j,a_j,c_j}},\quad\sum_jv_j=1'],
    [r'\hat u_i=\min[\max(d_i,\hat t_{i,h_i}),U_i],\quad e_i=\hat u_i-d_i'],
]

BETA_LATEX = [
    r'r_\beta(T)=22\left[\frac{44-T}{14}\left(\frac{T-8}{22}\right)^{22/14}\right]^\kappa\quad(8<T<44)',
    r'r_\beta(T)=0\quad\mathrm{otherwise},\qquad C(d)=\sum_{q=0}^{d}r_\beta(T_q)',
    r'd_h=\min\{d\in\{0,\ldots,H-1\}:C(d)\geq\theta_h\}',
    r'\hat t_h=\max\left[0,d_h-1+\frac{\theta_h-C(d_h-1)}{\max[C(d_h)-C(d_h-1),\epsilon_r]}\right]',
    r'\hat t_h^{\mathrm{fit}}=\hat t_h\quad(\mathrm{crossing\ found})',
    r'\hat t_h^{\mathrm{fit}}=H-1+\frac{\theta_h-C(H-1)}{\max[C(H-1)/H,\epsilon_{\mathrm{tail}}]}\quad(\mathrm{otherwise})',
]

ADDITIONAL_LATEX = {
    '3': [
        r'a_{zg}=\mathrm{clip}[\log(\Delta\theta_{\mathrm{pool},g})+\delta_{zg},-7,10]',
        r'\theta_{z,h}=\sum_{g=1}^{h}\exp(a_{zg})',
        r'\mathcal{L}_{\mathrm{reg}}=\mathcal{L}_{\mathrm{mixed}}+\frac{\eta}{17Z_a}\sum_{z\in\mathcal{Z}_a}\sum_{g=1}^{17}\delta_{zg}^{2}',
    ],
    '4': [
        r'\omega_q(a,b)=\max[0,\min(q+1,b)-\max(q,a)]',
        r'E_\tau(a,b)=\sum_{q=0}^{H-1}\omega_q(a,b)\mathbf{1}(T_{\max,q}\geq\tau)',
    ],
}

def equation_latex(content, number):
    number = str(number)
    if number in content.get('publication_equation_latex',{}):
        return content['publication_equation_latex'][number]
    if number in content.get('diagnostic_equations', {}):
        return content['diagnostic_equations'][number]['latex']
    if number.startswith('S'):
        if number == 'S3' and content.get('thermal_response', 'power') == 'beta':
            return BETA_LATEX
        return LATEX[int(number[1:]) - 1]
    if number in content.get('additional_equations', {}):
        return content['additional_equations'][number]['latex']
    if number in ADDITIONAL_LATEX:
        return ADDITIONAL_LATEX[number]
    return METRIC_LATEX[int(number) - 1]

def editable_equation(document, number, *, definition=True, thermal_response='power', model_family_count=6,
                      definition_text=None, equation_kind=None, source_number=None, publication_content=None):
    """One native 12-pt Office Math formula, followed by its own notation."""
    display_number=str(number)
    if (model_family_count==2 and publication_content is not None
            and display_number.startswith('S')
            and display_number in publication_content.get('publication_equation_latex',{})):
        from research.earths_future_revision.two_model_equations import write_equation
        write_equation(document,display_number)
        if definition:
            text=publication_content.get('publication_equation_definitions',{}).get(display_number,definition_text)
            if not text:raise ValueError('Two-model equation requires its publication definition')
            document.add_paragraph(text)
        return
    number = str(source_number or number)
    if number in ('1', '2'):
        error = sub(run('e'), 'i')
        expression = delimiter([error], '|', '|') if number == '1' else error
        word_equation(document, display_number, [run('MAE' if number == '1' else 'Bias', True),
            run(' = '), frac([run('1')], [run('N')]), summation('i=1', 'N', [expression])])
        document.paragraphs[-1].paragraph_format.keep_with_next = True
        if definition:
            document.add_paragraph(metric_definition(number, model_family_count=model_family_count))
        return
    def arr(*rows):
        return elem('eqArr', *[elem('e', *row) for row in rows])
    s = lambda name, index: sub(run(name), index)
    t = lambda index: sub(hat(run('t')), index)
    u = lambda index: sub(hat(run('u')), index)
    p = lambda index: s('p̃', index)
    probability = lambda index: [s('p', index), run('(d)')]
    provisional = lambda index: [p(index), run('(d)')]
    if number in ('S9', 'S10'):
        if number == 'S9':
            f = lambda c, h: [run('f('),s('c',c),run(','),s('h',h),run(')')]
            expression = [arr(
                [run('f(c,h) = max(|d − c| − h, 0)')],
                [s('A','c'), run(' = '), frac([run('1')],[run('2')]),
                 run('['),*f('M','B'),run(' − '),*f('B','B'),run(' + '),*f('M','M'),run(' − '),*f('B','M'),run(']')],
                [s('A','h'), run(' = '),*f('M','M'),run(' − '),*f('B','B'),run(' − '),s('A','c')])]
        else:
            expression = [arr(
                [run('C = '), frac([s('e','s'),run(' + '),s('e','e')],[run('2')]),run('; D = '),s('e','e'),run(' − '),s('e','s')],
                [run('g(C,D) = '),frac([run('|'),s('e','s'),run('| + |'),s('e','e'),run('|')],[run('2')]),
                 run(' = max'),delimiter([run('|C|, '),frac([run('|D|')],[run('2')])])])]
        word_equation(document,display_number,expression)
        document.paragraphs[-1].paragraph_format.keep_with_next=True
        return
    if number in ('3', '4'):
        if definition and not definition_text:
            raise ValueError('An additional equation requires its method-specific definition')
        if (equation_kind=='regional_calibration' or (equation_kind is None and number=='3')):
            expression = [arr(
                [s('a', 'zg'), run(' = '), run('clip', True), delimiter([
                    run('log', True), delimiter([s('Δθ', 'pool,g')]), run(' + '), s('δ', 'zg'),
                    run(', −7, 10')], '[', ']')],
                [s('θ', 'z,h'), run(' = '), summation('g=1', 'h', [run('exp', True),
                    delimiter([s('a', 'zg')])])],
                [s('ℒ', 'reg'), run(' = '), s('ℒ', 'mixed'), run(' + '),
                    frac([run('η')], [run('17 '), s('Z', 'a')]),
                    summation('z∈𝒵ₐ', '', [summation('g=1', '17', [sup(s('δ', 'zg'), '2')])])])]
        else:
            expression = [arr(
                [s('ω', 'q'), run('(a,b) = '), run('max', True), delimiter([
                    run('0, '), run('min', True), delimiter([run('q+1,b')]), run(' − '),
                    run('max', True), delimiter([run('q,a')])], '[', ']')],
                [s('E', 'τ'), run('(a,b) = '), summation('q=0', 'H−1', [s('ω', 'q'),
                    run('(a,b) '), run('1', True), delimiter([s('Tmax', 'q'), run(' ≥ τ')])])])]
        word_equation(document, display_number, expression)
        document.paragraphs[-1].paragraph_format.keep_with_next = True
        if definition:
            from .terminology import paper_language
            document.add_paragraph(paper_language(definition_text))
        return
    formulas = [
        [run('MAT = '), frac([run('1')], [run('30')]), summation('a=1981', '2010',
            [frac([run('1')], [s('N', 'a')]), summation('q=1', 'Nₐ',
                [frac([s('Tmin', 'a,q'), run(' + '), s('Tmax', 'a,q')], [run('2')])])])],
        [run('r(T) = '), cases([
            ([run('T − 8')], [run('8 ≤ T ≤ 30')]),
            ([frac([run('22(44 − T)')], [run('14')])], [run('30 < T < 44')]),
            ([run('0')], [run('otherwise', True)]),
        ])],
        [arr([s('r', 'α'), run('(T) = 22'),
            sup(delimiter([frac([run('r(T)')], [run('22')])], '[', ']'), 'α'),
            run('; C(d) = '), summation('q=0', 'd', [s('r', 'α'), run('('), s('T', 'q'), run(')')])],
            [t('h'), run(' = first interpolated crossing of '), s('θ', 'h')])],
        [arr([run('ℒ = '), frac([run('1')], [run('10 days', True)]),
            summation('i', '', [s('w', 'i'), delimiter([t('i,hᵢ'), run(' − '), s('t', 'i')], '|', '|')])],
            [run(' − λ '), summation('j', '', [s('v', 'j'), run(' log max['), s('p', 'cⱼ'),
                run('('), s('d', 'j'), run('), ε]')]), run(' + ℛ')])],
        [arr([s('τ', 'h'), run(' = '), s('max', '1≤g≤h'), t('g'), run('; '), s('a', 'h'),
            run('(d) = σ'), delimiter([frac([run('d − '), s('τ', 'h')], [s('s', 'day')])])],
            [p('0'), run(' = 1 − '), s('a', '1'), run('; '), p('k'), run(' = '),
             s('a', 'k'), run(' − '), s('a', 'k+1'), run(' (1 ≤ k < 17); '), p('17'), run(' = '), s('a', '17')],
            [*probability('k'), run(' = '), frac([run('max['), *provisional('k'), run(', ε]')],
                [summation('b=0', '17', [run('max['), *provisional('b'), run(', ε]')])])])],
        [arr([t('h'), run(' = w(x)'), t('h,MLP'), run(' + [1 − w(x)]'), t('h,NL')],
            [run('w(x) = '), sup(delimiter([run('min'), delimiter([run('1, '),
                frac([run('ρ')], [run('max[δ(x), '), sup(run('10'), '−12'), run(']')])])], '[', ']'), '2')])],
        [arr([s('w', 'i'), run(' = '), frac([run('1')], [s('K', 'D'), run(' '), s('S', 'D,hᵢ'),
            s('Y', 'D,ℓᵢ,hᵢ'), s('N', 'D,ℓᵢ,aᵢ,hᵢ')]), run('; '), summation('i', '', [s('w', 'i')]), run(' = 1')],
            [s('v', 'j'), run(' = '), frac([run('1')], [s('K', 'V'), run(' '), s('S', 'V,cⱼ'),
             s('Y', 'V,ℓⱼ,cⱼ'), s('N', 'V,ℓⱼ,aⱼ,cⱼ')]), run('; '), summation('j', '', [s('v', 'j')]), run(' = 1')])],
        [u('i'), run(' = min'), delimiter([run('max'), delimiter([s('d', 'i'), run(', '), t('i,hᵢ')]),
            run(', '), s('U', 'i')], '[', ']'), run('; '), s('e', 'i'), run(' = '), u('i'), run(' − '), s('d', 'i')],
    ]
    if thermal_response == 'beta':
        kernel = [frac([run('44 − T')], [run('14')]),
                  sup(delimiter([frac([run('T − 8')], [run('22')])]), '22/14')]
        formulas[2] = [arr(
            [s('r', 'β'), run('(T) = 22'), sup(delimiter(kernel, '[', ']'), 'κ'), run(' (8 < T < 44)')],
            [s('r', 'β'), run('(T) = 0 otherwise; C(d) = '),
             summation('q=0', 'd', [s('r', 'β'), run('('), s('T', 'q'), run(')')])],
            [s('d', 'h'), run(' = min'), delimiter([run('d ∈ {0, …, H − 1}: C(d) ≥ '), s('θ', 'h')], '{', '}')],
            [t('h'), run(' = max'), delimiter([run('0, '), s('d', 'h'), run(' − 1 + '),
                frac([s('θ', 'h'), run(' − C('), s('d', 'h'), run(' − 1)')],
                     [run('max[C('), s('d', 'h'), run(') − C('), s('d', 'h'), run(' − 1), '), s('ε', 'r'), run(']')])], '[', ']')],
            [sup(t('h'), 'fit'), run(' = '), t('h'), run(' (crossing found)')],
            [sup(t('h'), 'fit'), run(' = H − 1 + '),
                frac([s('θ', 'h'), run(' − C(H − 1)')],
                     [run('max[C(H − 1)/H, '), s('ε', 'tail'), run(']')]), run(' (otherwise)')])]
    word_equation(document, display_number, formulas[int(number[1:]) - 1])
    document.paragraphs[-1].paragraph_format.keep_with_next = True
    if definition:
        document.add_paragraph(supplementary_definition(number, thermal_response=thermal_response))

def editable_metric_equations(document, *, model_family_count=6):
    for number in ('1', '2'):
        editable_equation(document, number, model_family_count=model_family_count)

def editable_equations(document, *, thermal_response='power'):
    for number in SUPPLEMENTARY_DEFINITIONS:
        editable_equation(document, number, thermal_response=thermal_response)

def verify_pdf_line_numbers(document, table_regions=None):
    """Check the saved PDF's continuous sequence, baselines and clear margin."""
    table_regions = table_regions or {}
    sequence = []
    per_page = []
    for page_number, page in enumerate(document, 1):
        lines = list(pdf_text_lines(page))
        numbers = sorted((line for line in lines if _is_number(line)), key=lambda line: line['bbox'][1])
        body = [line for line in lines if not _is_number(line) and not _is_footer(page, line, page_number)]
        body_baselines = [max(span['origin'][1] for span in line['spans']) for line in body]
        if not numbers:
            regions = [pymupdf.Rect(rect) for rect in table_regions.get(page_number, [])]
            for line in body:
                rect = pymupdf.Rect(line['bbox'])
                midpoint = pymupdf.Point((rect.x0 + rect.x1) / 2, (rect.y0 + rect.y1) / 2)
                assert any(region.contains(midpoint) for region in regions), f'Unnumbered prose on page {page_number}'
            assert body and regions, f'Unexpected blank page {page_number}'
            per_page.append(0)
            continue
        previous = None
        for line in numbers:
            rect = pymupdf.Rect(line['bbox'])
            baseline = max(span['origin'][1] for span in line['spans'])
            assert rect.x0 >= 0 and rect.x1 <= NUMBER_BOUNDARY
            assert rect.y0 >= 0 and rect.y1 <= page.rect.height
            assert previous is None or not rect.intersects(previous), 'Two line numbers overlap'
            previous = rect
            assert all(abs(span['size'] - NUMBER_FONT_SIZE) < .01 for span in line['spans'])
            assert any(abs(baseline - value) < .1 for value in body_baselines), 'Number has no corresponding text baseline'
            assert not any(rect.intersects(pymupdf.Rect(item['bbox'])) for item in body), 'Line number overlaps manuscript text'
            assert not any(rect.intersects(image['bbox']) for image in page.get_image_info()), 'Line number overlaps a figure'
            sequence.append(int(_line_text(line).strip()))
        per_page.append(len(numbers))
    assert sequence == list(range(1, len(sequence) + 1)), 'Line numbers restart, skip or repeat'
    return dict(continuous=True, count=len(sequence), first=1, last=sequence[-1],
                numbers_per_page=per_page, font_size_pt=NUMBER_FONT_SIZE,
                right_edge_cm=.78, no_clipping_or_overlap=True)

def verify_layout(destination,content,stem,figures,table_regions=None):
    destination=Path(destination);placements=figure_placements(content,figures)
    doc=Document(destination/f'{stem}.docx');body=list(doc.element.body)
    ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main',
        'a':'http://schemas.openxmlformats.org/drawingml/2006/main',
        'r':'http://schemas.openxmlformats.org/officeDocument/2006/relationships',
        'wp':'http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing'}
    def text(element):return ''.join(node.text or '' for node in element.findall('.//w:t',ns))
    for section in doc.sections:
        setting=section._sectPr.find('w:lnNumType',ns)
        assert setting is not None and setting.get('{'+ns['w']+'}restart')=='continuous'
        assert setting.get('{'+ns['w']+'}countBy')=='1'
        assert abs(section.left_margin.pt-int(setting.get('{'+ns['w']+'}distance'))/20-NUMBER_RIGHT)<.1
    texts=[text(e) for e in body];captions={f:caption_text(f,(destination/'figures'/f'{f}_caption.txt').read_text()) for f in figures}
    pdf=pymupdf.open(destination/f'{stem}.pdf');pdf_text=[];image_positions=[]
    digest=lambda value:hashlib.sha256(value).hexdigest()
    expected={}
    for figure in figures:
        with Image.open(destination/'figures'/f'{figure}.png') as image:expected[figure]=digest(image.convert('RGB').tobytes())
    # PDF stores each image once; decode it to verify the actual embedded picture.
    decoded={}
    for index,page in enumerate(pdf):
        pdf_text.append(pdf_body_text(page,index+1))
        for entry in page.get_images(full=True):
            xref=entry[0]
            if xref not in decoded:
                pix=pymupdf.Pixmap(pdf,xref)
                if pix.alpha:pix=pymupdf.Pixmap(pix,0)
                decoded[xref]=digest(pix.samples)
            matches=[figure for figure,value in expected.items() if value==decoded[xref]]
            if not matches:
                raise ValueError('Unexpected raster image in the document; equations must remain vector')
            assert len(matches)==1;figure=matches[0]
            for rect in page.get_image_rects(xref):
                assert abs(rect.width*2.54/72-19)<1e-4
                assert rect.x0>=0 and rect.x1<=page.rect.width+.01 and rect.y0>=0 and rect.y1<=page.rect.height+.01
                prefix=re.match(r'Fig\.\s*S?\d+\.\s*[^.]+\.',captions[figure]).group(0)
                caption=page.search_for(prefix)
                assert caption and min(r.y0 for r in caption)>=rect.y1-1
                image_positions.append(dict(figure=figure,page=index+1,width_cm=19,bounds_pt=list(rect),caption_same_page=True))
    combined=normalized(''.join(pdf_text));records=[];drawing_indices=[]
    for (section,index),placed in placements.items():
        paragraph=content['sections'][section][1][index]
        location=[i for i,t in enumerate(texts) if normalized(t)==normalized(paragraph)]
        assert len(location)==1;current=location[0]+1
        offset=combined.find(normalized(paragraph));assert offset>=0
        offset+=len(normalized(paragraph))
        for figure in placed:
            picture=body[current];caption=body[current+1]
            assert picture.find('w:pPr/w:suppressLineNumbers',ns) is not None
            blips=picture.findall('.//a:blip',ns);assert len(blips)==1
            relationship=blips[0].get('{'+ns['r']+'}embed')
            assert digest(doc.part.rels[relationship].target_part.blob)==digest((destination/'figures'/f'{figure}.png').read_bytes())
            extent=picture.find('.//wp:extent',ns);assert abs(int(extent.get('cx'))/360000-19)<1e-5
            assert normalized(text(caption))==normalized(captions[figure])
            title_runs=caption.findall('w:r',ns)
            assert title_runs and title_runs[0].find('w:rPr/w:b',ns) is not None
            bold_prefix=[]
            for run in title_runs:
                if run.find('w:rPr/w:b',ns) is None:break
                bold_prefix.append(text(run))
            assert ''.join(bold_prefix)==caption_parts(figure,(destination/'figures'/f'{figure}_caption.txt').read_text())[0]
            assert combined[offset:].startswith(normalized(captions[figure])),f'Intervening PDF text before {figure}'
            offset+=len(normalized(captions[figure]));drawing_indices.append(current)
            records.append(dict(figure=figure,section=content['sections'][section][0],paragraph=index,word_immediately_after_citation=True,pdf_immediately_after_citation=True))
            current+=2
    assert [r['figure'] for r in records]==figures
    image_positions.sort(key=lambda r: (r['page'], r['bounds_pt'][1], r['bounds_pt'][0]))
    assert [r['figure'] for r in image_positions]==figures
    all_drawings=[i for i,e in enumerate(body) if e.findall('.//w:drawing',ns)]
    assert all_drawings==drawing_indices
    if content['references'] and drawing_indices:
        reference_index=texts.index('References');assert max(drawing_indices)<reference_index
    numbering=verify_pdf_line_numbers(pdf, table_regions)
    pdf.close()
    return dict(complete=True,document=stem,figures=len(figures),placements=records,pdf_images=image_positions,
                no_end_appended_figures=True,actual_embedded_images_match_sources=True,
                native_word_line_numbers='continuous',pdf_line_numbers=numbering,
                descriptive_caption_titles=True,caption_titles_bold=True)

def _word_document(c, filename, stems, destination, figure_directory, include_abstract=True, *, destinations=None):
    doc=Document();article.render.configure(doc)
    article.configure_word_line_numbers(doc)
    doc.core_properties.author=c['author'].replace('*','')
    doc.core_properties.title=c['title']
    placements=figure_placements(c,stems)
    agu_front_matter = include_abstract and c.get('target_journal') == "Earth's Future"
    def figure(stem):
        p=doc.add_paragraph();fmt=p.paragraph_format
        fmt.left_indent=fmt.right_indent=article.Cm(-1.5);fmt.line_spacing=1
        fmt.space_before=fmt.space_after=article.Pt(6);fmt.keep_with_next=True;fmt.keep_together=True
        p.add_run().add_picture(str(figure_directory/f'{stem}.png'),width=article.Cm(19))
        article.suppress_word_line_numbers(p)
        title,description=caption_parts(stem,(figure_directory/f'{stem}_caption.txt').read_text())
        p=doc.add_paragraph();p.add_run(title).bold=True;p.add_run(' '+description);fmt=p.paragraph_format
        fmt.left_indent=fmt.right_indent=article.Cm(-1.5);fmt.line_spacing=1.15
        fmt.keep_together=True;fmt.keep_with_next=False;fmt.space_after=article.Pt(6)
    doc.add_paragraph(c['title'],'Title');article.word_authors(doc,c);article.word_affiliations(doc,c);doc.add_paragraph(c['email'])
    if include_abstract:
        if agu_front_matter:
            doc.add_heading('Key Points', level=1)
            for index, point in enumerate(c['key_points']):
                paragraph = doc.add_paragraph(point)
                paragraph.paragraph_format.keep_with_next = index < len(c['key_points']) - 1
                paragraph.paragraph_format.keep_together = True
                paragraph.paragraph_format.line_spacing = 1.5
            doc.add_page_break()
        if c.get('abstract_sections'):
            doc.add_page_break()
        doc.add_heading('Abstract',level=1)
        if c.get('abstract_sections'):
            for label,text in c['abstract_sections']:
                paragraph=doc.add_paragraph();paragraph.add_run(label+': ').bold=True;paragraph.add_run(text)
                paragraph.paragraph_format.keep_together=True
                paragraph.paragraph_format.keep_with_next=True
                paragraph.paragraph_format.line_spacing=1.5
        else:
            paragraph = doc.add_paragraph(c['abstract'])
            if agu_front_matter:
                paragraph.paragraph_format.line_spacing = 1.5
        if agu_front_matter:
            doc.add_heading('Plain Language Summary', level=1)
            doc.add_paragraph(c['plain_language_summary']).paragraph_format.line_spacing = 1.5
        keyword_paragraph=doc.add_paragraph('Keywords: '+c['keywords'])
        if c.get('abstract_sections'): keyword_paragraph.paragraph_format.line_spacing=1.5
        if c.get('abstract_sections'):
            doc.add_page_break()
    for section,(label,paragraphs) in enumerate(c['sections']):
        if agu_front_matter and label in ('Key Points', 'Plain Language Summary'):
            continue
        doc.add_heading(label,level=2 if re.match(r'^\d+\.\d+',label) else 1)
        for index,p in enumerate(paragraphs):
            if number := equation_before(c, p):
                editable_equation(doc, number, definition=False, thermal_response=c.get('thermal_response', 'power'),
                                  model_family_count=c.get('model_family_count', 6),
                                  equation_kind=c.get('additional_equations',{}).get(number,{}).get('kind'),
                                  source_number=c.get('equation_source_numbers',{}).get(number),
                                  publication_content=c)
            doc.add_paragraph(p)
            for stem in placements.get((section,index),[]):figure(stem)
        if re.match(r'^2\.2\b',label) and 'table1' in c:
            p=doc.add_paragraph(c.get('table1_caption',article.TABLE1_CAPTION));p.paragraph_format.keep_with_next=True
            table=doc.add_table(rows=1,cols=4);table.style='Table Grid'
            for cell,text in zip(table.rows[0].cells,c.get('table1_headers',article.TABLE1_HEADERS)):cell.text=text
            for row in c['table1']:
                for cell,text in zip(table.add_row().cells,row):cell.text=text
        if re.match(r'^3\.1\b',label) and 'table2' in c:
            caption=doc.add_paragraph(c['table2_caption']);caption.paragraph_format.keep_with_next=True
            table=doc.add_table(rows=1,cols=len(c['table2_headers']));table.style='Table Grid';table.autofit=False
            for i,column in enumerate(table.columns):column.width=article.Cm(4.2 if i==0 else 11.8/(len(c['table2_headers'])-1))
            for cell,text in zip(table.rows[0].cells,c['table2_headers']):cell.text=text
            for row in c['table2']:
                for cell,text in zip(table.add_row().cells,row):cell.text=text
            for row_index,row in enumerate(table.rows):
                for i,cell in enumerate(row.cells):
                    cell.width=article.Cm(4.2 if i==0 else 11.8/(len(c['table2_headers'])-1))
                    for p in cell.paragraphs:
                        p.paragraph_format.line_spacing=1.1
                        p.paragraph_format.keep_with_next=(row_index<len(table.rows)-1)
        for item in c.get('tables',[]):
            if item['after_section']!=label:continue
            paragraph=doc.add_paragraph(item['caption']);paragraph.paragraph_format.keep_with_next=True
            table=doc.add_table(rows=1,cols=len(item['headers']));table.style='Table Grid'
            if item.get('column_widths_cm'):
                if len(item['column_widths_cm'])!=len(item['headers']):raise ValueError('Table widths must match columns')
                table.autofit=False
                for column,width in zip(table.columns,item['column_widths_cm']):column.width=article.Cm(width)
            for cell,text in zip(table.rows[0].cells,item['headers']):cell.text=text
            for values in item['rows']:
                for cell,text in zip(table.add_row().cells,values):cell.text=text
            if item.get('column_widths_cm'):
                for row in table.rows:
                    for cell,width in zip(row.cells,item['column_widths_cm']):cell.width=article.Cm(width)
    if c['references']:
        doc.add_heading('References',level=1)
        for p in c['references']:doc.add_paragraph(p)
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                for paragraph in cell.paragraphs:article.suppress_word_line_numbers(paragraph)
    cross_references=apply_word_references(doc,destinations or catalogue({filename:c}),filename)
    doc.save(destination/filename)
    return cross_references

def _pdf_document(c, filename, stems, destination, figure_directory, number_pdf, *, destinations=None):
    for name,font in [('Article','DejaVu Serif'),('ArticleBold','DejaVu Serif:bold')]:article.pdfmetrics.registerFont(article.TTFont(name,article.font_manager.findfont(font)))
    article.pdfmetrics.registerFont(article.TTFont('ArticleSymbols', article.font_manager.findfont('STIXGeneral')))
    article.pdfmetrics.registerFontFamily('Article',normal='Article',bold='ArticleBold')
    body=article.ParagraphStyle('body',fontName='Article',fontSize=12,leading=24,alignment=article.TA_JUSTIFY,spaceAfter=6)
    summary_style=article.ParagraphStyle('summary',parent=body,leading=18,alignment=0)
    heading=article.ParagraphStyle('heading',parent=body,fontName='ArticleBold',alignment=0,spaceBefore=12,keepWithNext=True)
    title=article.ParagraphStyle('title',parent=heading,fontSize=16,leading=23)
    caption=article.ParagraphStyle('caption',parent=body,fontSize=8,leading=11)
    tabletext=article.ParagraphStyle('tabletext',parent=caption,alignment=0)
    doc=article.BaseDocTemplate(str(destination/filename),pagesize=article.A4,title=c['title'],author=c['author'].replace('*',''));w,h=article.A4;cm=72/2.54
    def footer(canvas,document):canvas.setFont('Article',10);canvas.drawCentredString(w/2,1.1*cm,str(document.page))
    doc.addPageTemplates([article.PageTemplate(id='body',frames=[article.Frame(2.5*cm,2.2*cm,w-5*cm,h-4.4*cm,leftPadding=0,rightPadding=0,topPadding=0,bottomPadding=0)],onPage=footer)])
    targets=destinations or catalogue({filename.removesuffix('.pdf')+'.docx':c})
    def p(text,style=body):
        if style is caption and (match:=re.match(r'^Table\s+(S?\d+)\.',text)):
            escaped=('<a name="table_'+match[1]+'"/>'+article.html.escape(text[:match.end()])+
                pdf_reference_markup(text[match.end():],targets,filename.removesuffix('.pdf')+'.docx'))
        else:
            escaped = pdf_reference_markup(text,targets,filename.removesuffix('.pdf')+'.docx')
        escaped=escaped.replace('\n', '<br/>')
        for symbol in 'ℒℛℓ':
            escaped = escaped.replace(symbol, '<font name="ArticleSymbols">' + symbol + '</font>')
        return article.Paragraph(escaped,style)
    story=[p(c['title'],title),article.Paragraph(article.pdf_authors(c),body),
           *[article.Paragraph(value,body) for value in article.pdf_affiliations(c)],p(c['email'])]
    agu_front_matter = 'abstract' in c and c.get('target_journal') == "Earth's Future"
    if 'abstract' in c:
        if agu_front_matter:
            points = [p('Key Points', heading), *[p(point, summary_style) for point in c['key_points']]]
            story.extend([article.KeepTogether(points), article.PageBreak()])
        abstract_story = [p('Abstract',heading)]
        if c.get('abstract_sections'):
            abstract_style=article.ParagraphStyle('structured_abstract',parent=body,leading=18)
            abstract_story.extend(article.Paragraph('<b>'+article.html.escape(label)+':</b> '+article.html.escape(text),abstract_style) for label,text in c['abstract_sections'])
        else:abstract_story.append(p(c['abstract'], summary_style if agu_front_matter else body))
        if agu_front_matter:
            abstract_story.extend([p('Plain Language Summary', heading), p(c['plain_language_summary'], summary_style)])
        abstract_story.append(p('Keywords: '+c['keywords'],abstract_style if c.get('abstract_sections') else body))
        if c.get('abstract_sections'):
            story.extend([article.PageBreak(), article.KeepTogether(abstract_story), article.PageBreak()])
        else:
            story.extend(abstract_story)
    placements=figure_placements(c,stems)
    for section,(label,paragraphs) in enumerate(c['sections']):
        if agu_front_matter and label in ('Key Points', 'Plain Language Summary'):
            continue
        story.append(p(label,heading))
        for index,t in enumerate(paragraphs):
            if number := equation_before(c, t):
                formula = pdf_equation(equation_latex(c, number), number,
                    publication_override=number in c.get('publication_equation_latex',{}))
                formula.keepWithNext = True
                story.append(formula)
            story.append(p(t))
            for stem in placements.get((section,index),[]):
                item=caption_figure(figure_directory/f'{stem}.png',(figure_directory/f'{stem}_caption.txt').read_text().strip(),caption,
                    destinations=targets,filename=filename.removesuffix('.pdf')+'.docx')
                if item.wrap(w-5*cm,h-4.4*cm)[1]>h-4.4*cm:raise ValueError('Native figure/caption exceeds article.A4 text height: '+stem)
                story.append(item)
        if re.match(r'^2\.2\b',label) and 'table1' in c:
            table=article.ManuscriptTable([[p(str(t),tabletext) for t in row] for row in [c.get('table1_headers',article.TABLE1_HEADERS)]+c['table1']],colWidths=[6.4*cm,2*cm,3.5*cm,4.1*cm],repeatRows=1)
            table.setStyle(article.TableStyle([('VALIGN',(0,0),(-1,-1),'TOP'),('LINEBELOW',(0,0),(-1,0),.6,article.colors.black),('LINEBELOW',(0,-1),(-1,-1),.6,article.colors.black),('LEFTPADDING',(0,0),(-1,-1),3),('RIGHTPADDING',(0,0),(-1,-1),3)]))
            story.append(article.KeepTogether([p(c.get('table1_caption',article.TABLE1_CAPTION),caption),table]))
        if re.match(r'^3\.1\b',label) and 'table2' in c:
            widths=[4.2*cm]+[11.8*cm/(len(c['table2_headers'])-1)]*(len(c['table2_headers'])-1)
            table=article.ManuscriptTable([[p(str(t),tabletext) for t in row] for row in [c['table2_headers']]+c['table2']],colWidths=widths,repeatRows=1)
            table.setStyle(article.TableStyle([('VALIGN',(0,0),(-1,-1),'TOP'),('LINEBELOW',(0,0),(-1,0),.6,article.colors.black),('LINEBELOW',(0,-1),(-1,-1),.6,article.colors.black),('LEFTPADDING',(0,0),(-1,-1),3),('RIGHTPADDING',(0,0),(-1,-1),3),('BOTTOMPADDING',(0,0),(-1,-1),7)]))
            story.append(article.KeepTogether([p(c['table2_caption'],caption),table]))
        for item in c.get('tables',[]):
            if item['after_section']!=label:continue
            table=article.ManuscriptTable([[p(str(t),tabletext) for t in row] for row in [item['headers']]+item['rows']],
                colWidths=([width*cm for width in item['column_widths_cm']] if item.get('column_widths_cm') else
                    [4.2*cm]+[11.8*cm/(len(item['headers'])-1)]*(len(item['headers'])-1)),repeatRows=1)
            table.setStyle(article.TableStyle([('VALIGN',(0,0),(-1,-1),'TOP'),('LINEBELOW',(0,0),(-1,0),.6,article.colors.black),
                ('LINEBELOW',(0,-1),(-1,-1),.6,article.colors.black),('LEFTPADDING',(0,0),(-1,-1),3),('RIGHTPADDING',(0,0),(-1,-1),3),('BOTTOMPADDING',(0,0),(-1,-1),7)]))
            story.append(article.KeepTogether([p(item['caption'],caption),table]))
    if c['references']:story.append(p('References',heading));story.extend(p(t) for t in c['references'])
    doc.build(story)
    number_pdf(destination/filename,getattr(doc.canv,'_manuscript_table_regions',{}))

def render_documents(base=None, paper=None, figures=None, *, source=None, destination=None, study_version=VERSION):
    """Render a release paper directory; also accept legacy source/destination keywords."""
    from .data import BASE
    if source is not None or destination is not None:
        source = resolve_legacy_path(source) if source is not None else paper_directory(BASE)
        destination = resolve_legacy_path(destination) if destination is not None else source
    else:
        base = release_directory(base) if base is not None else Path(BASE)
        if (base / 'article_content.json').is_file():
            source, destination = base, Path(paper) if paper is not None else base
        else:
            source = destination = Path(paper) if paper is not None else paper_directory(base) 
    destination.mkdir(parents=True, exist_ok=True)
    (destination / 'figure_titles.json').write_text(json.dumps(TITLES, indent=2) + '\n')
    figures = Path(figures) if figures else source / 'figures'
    source_contents={name:json.loads((source/content).read_text()) for name,content in
        [('manuscript.docx','article_content.json'),('supplementary_material.docx','supplementary_content.json')]}
    destinations=catalogue(source_contents)
    if figures.resolve() != (destination / 'figures').resolve():
        shutil.copytree(figures, destination / 'figures', dirs_exist_ok=True)
    records = []
    regions_by_path = {}
    def number_pdf(path, table_regions=None):
        regions_by_path[str(Path(path))] = table_regions or {}
        return add_pdf_line_numbers(path, table_regions)
    for filename, stem, stems in [
        ('article_content.json', 'manuscript', MAIN_FIGURES),
        ('supplementary_content.json', 'supplementary_material', SUPPLEMENTARY_FIGURES)]:
        content = json.loads((source / filename).read_text())
        stems = content.get('figure_stems', stems)
        assert content['study_version'] == study_version
        content = prepare_equation_content(content, supplementary=stem == 'supplementary_material')
        equations = len(content['equation_definitions'])
        cross_references=_word_document(content, stem + '.docx', stems, destination, destination / 'figures', stem == 'manuscript',destinations=destinations)
        document = Document(destination / (stem + '.docx'))
        for table in document.tables:
            properties = table.rows[0]._tr.get_or_add_trPr()
            properties.append(etree.Element('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}tblHeader'))
            for row in table.rows:
                row._tr.get_or_add_trPr().append(etree.Element('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}cantSplit'))
        document.save(destination / (stem + '.docx'))
        _pdf_document(content, stem + '.pdf', stems, destination, destination / 'figures', number_pdf,destinations=destinations)
        record = verify_layout(destination, content, stem, stems, regions_by_path[str(destination / (stem + '.pdf'))])
        word_paragraphs = Document(destination / (stem + '.docx')).paragraphs
        word_text = normalized(''.join(p.text for p in word_paragraphs))
        with pymupdf.open(destination / (stem + '.pdf')) as pdf:
            pdf_text = normalized(''.join(pdf_body_text(page, i + 1) for i, page in enumerate(pdf)))
            record['pdf_pages'] = len(pdf)
        for paragraph in [p for _, paragraphs in content['sections'] for p in paragraphs] + content['references']:
            assert normalized(paragraph) in word_text and normalized(paragraph) in pdf_text, paragraph[:100]
        with ZipFile(destination / (stem + '.docx')) as archive:
            xml = etree.fromstring(archive.read('word/document.xml'))
        ns = {'m':'http://schemas.openxmlformats.org/officeDocument/2006/math',
            'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
        assert len(xml.findall('.//m:oMath', ns)) == equations
        assert len(xml.findall('.//w:tbl', ns)) == len(content.get('tables', []))
        definitions = iter(content['equation_definitions'].values())
        for index, paragraph in enumerate(word_paragraphs):
            if paragraph._p.findall('.//m:oMath', ns):
                assert word_paragraphs[index + 1].text == next(definitions)
                assert set(paragraph._p.xpath('.//m:r/w:rPr/w:sz/@w:val')) == {'24'}
        all_word_text = normalized(''.join(xml.xpath('.//w:t/text()', namespaces=ns)))
        for table in content.get('tables', []):
            for row in [table['headers']] + table['rows']:
                row_text = normalized(''.join(str(value) for value in row))
                assert row_text in all_word_text and row_text in pdf_text, row
        record.update(formal_text_matches_frozen_source=True, editable_equations=equations,
            cross_references=cross_references,table_font_pt=8,caption_font_pt=8,title_border=False,
            editable_tables=len(content.get('tables', [])), table_contents_match_source=True,
            pdf_equations='vector glyphs and rules', source_content_sha256=hashlib.sha256((source / filename).read_bytes()).hexdigest(),
            equation_definitions_immediately_follow=True, equation_base_font_size_pt=12,
            thermal_response_equation_profile=content.get('thermal_response', 'power'),
            output_sha256={ext: hashlib.sha256((destination / (stem + '.' + ext)).read_bytes()).hexdigest() for ext in ['docx', 'pdf']})
        records.append(record)
    locations={}
    for filename,content in source_contents.items():
        targets={figure_key(stem):re.match(r'^Fig\.\s*S?\d+\.\s*[^.]+\.',
            caption_text(stem,(figures/(stem+'_caption.txt')).read_text())).group(0)
            for stem in content.get('figure_stems',[])}
        targets.update({'table_'+re.match(r'^Table\s+(S?\d+)\.',item['caption'])[1]:
            re.match(r'^Table\s+S?\d+\.\s*[^.]+\.',item['caption']).group(0) for item in content.get('tables',[])})
        pdfname=filename.removesuffix('.docx')+'.pdf'
        with pymupdf.open(destination/pdfname) as pdf:
            for key,text in targets.items():
                matches=[(index,rects[0]) for index,page in enumerate(pdf) if (rects:=page.search_for(text))]
                if len(matches)!=1:raise ValueError('Caption PDF destination is not unique: '+key)
                page,rect=matches[0]
                locations[key]=dict(file=pdfname,page=page,point=[rect.x0,rect.y0])
    pdf_links=finalize_pdf_links(destination,locations)
    for record in records:
        record['remote_pdf_cross_references']=pdf_links[record['document']+'.pdf']
        record['output_sha256']['pdf']=hashlib.sha256((destination/(record['document']+'.pdf')).read_bytes()).hexdigest()
    result = dict(complete=True, study_version=study_version, documents=records,
        figure_placement='Immediately after first citation; native 19 cm', external_paths_required=False)
    (destination / 'verification.json').write_text(json.dumps(result, indent=2) + '\n')
    return result

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, default=ROOT / 'paper')
    parser.add_argument('--output', type=Path, default=ROOT / 'paper')
    parser.add_argument('--figures', type=Path)
    parser.add_argument('--study-version', default=VERSION)
    args = parser.parse_args()
    print(json.dumps(render_documents(source=args.source, destination=args.output, figures=args.figures,
        study_version=args.study_version)))
