"""Continuous manuscript line numbers without contaminating extracted body text."""

from collections import defaultdict

from pathlib import Path

from docx.enum.style import WD_STYLE_TYPE

from docx.oxml import OxmlElement

from docx.oxml.ns import qn

from docx.shared import Pt, RGBColor

import pymupdf

from reportlab.platypus import Table

CM = 72 / 2.54

NUMBER_RIGHT = .78 * CM

NUMBER_FONT_SIZE = 8

NUMBER_BOUNDARY = NUMBER_RIGHT + 1

def configure_word_line_numbers(document):
    """Place native continuous Word numbering outside the widest figure caption."""
    for section in document.sections:
        for existing in section._sectPr.findall(qn('w:lnNumType')):
            section._sectPr.remove(existing)
        settings = OxmlElement('w:lnNumType')
        for key, value in [('countBy', '1'), ('start', '1'), ('restart', 'continuous'),
                           ('distance', str(round((section.left_margin.pt - NUMBER_RIGHT) * 20)))]:
            settings.set(qn('w:' + key), value)
        section._sectPr.append(settings)
    style = (document.styles['Line Number'] if 'Line Number' in document.styles
             else document.styles.add_style('Line Number', WD_STYLE_TYPE.CHARACTER))
    style.font.name = 'Times New Roman'
    style.font.size = Pt(NUMBER_FONT_SIZE)
    style.font.color.rgb = RGBColor.from_string('777777')

def suppress_word_line_numbers(paragraph):
    settings = paragraph._p.get_or_add_pPr()
    if settings.find(qn('w:suppressLineNumbers')) is None:
        settings.append(OxmlElement('w:suppressLineNumbers'))

class ManuscriptTable(Table):
    """Retain rendered table bounds so table-cell lines stay unnumbered."""
    def draw(self):
        super().draw()
        canvas = self.canv
        regions = getattr(canvas, '_manuscript_table_regions', None)
        if regions is None:
            regions = canvas._manuscript_table_regions = defaultdict(list)
        left, bottom = canvas.absolutePosition(0, 0)
        right, top = canvas.absolutePosition(self._width, self._height)
        page_height = canvas._pagesize[1]
        regions[canvas.getPageNumber()].append((left, page_height - top, right, page_height - bottom))

def pdf_text_lines(page):
    flags = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES
    for block in page.get_text('dict', flags=flags)['blocks']:
        for line in block.get('lines', []):
            if ''.join(span['text'] for span in line['spans']).strip():
                yield line

def _line_text(line):
    return ''.join(span['text'] for span in line['spans'])

def _is_number(line):
    return line['bbox'][2] <= NUMBER_BOUNDARY and _line_text(line).strip().isdecimal()

def _is_footer(page, line, page_number):
    return line['bbox'][1] > page.rect.height - 45 and _line_text(line).strip() == str(page_number)

def pdf_body_text(page, page_number=None):
    """Extract body, caption and table text while omitting margin numbers/footer."""
    page_number = page.number + 1 if page_number is None else page_number
    return '\n'.join(_line_text(line) for line in pdf_text_lines(page)
                     if not _is_number(line) and not _is_footer(page, line, page_number))

def add_pdf_line_numbers(path, table_regions=None):
    """Number actual rendered text baselines continuously, excluding table cells."""
    path = Path(path)
    table_regions = table_regions or {}
    sequence = 0
    with pymupdf.open(path) as document:
        for page_number, page in enumerate(document, 1):
            excluded = [pymupdf.Rect(rect) for rect in table_regions.get(page_number, [])]
            lines = [line for line in pdf_text_lines(page)
                     if not _is_footer(page, line, page_number) and not _is_number(line)]
            baselines = set()
            for line in lines:
                rect = pymupdf.Rect(line['bbox'])
                midpoint = pymupdf.Point((rect.x0 + rect.x1) / 2, (rect.y0 + rect.y1) / 2)
                if any(region.contains(midpoint) for region in excluded):
                    continue
                # Justified word gaps and font changes can split one visible line
                # into several extraction lines. Their common baseline counts once.
                baselines.add(round(max(span['origin'][1] for span in line['spans']), 2))
            for baseline in sorted(baselines):
                sequence += 1
                value = str(sequence)
                width = pymupdf.get_text_length(value, fontname='helv', fontsize=NUMBER_FONT_SIZE)
                left = NUMBER_RIGHT - width
                if left < 0:
                    raise ValueError('Line-number margin exceeds the page boundary')
                page.insert_text((left, baseline), value, fontsize=NUMBER_FONT_SIZE,
                                 fontname='helv', color=(.47, .47, .47))
        temporary = path.with_suffix('.numbered.pdf')
        document.save(temporary, garbage=4, deflate=True)
    temporary.replace(path)
    return sequence

def verify_pdf_line_numbers(document):
    """Check the saved PDF's continuous sequence, baselines and clear margin."""
    sequence = []
    per_page = []
    for page_number, page in enumerate(document, 1):
        lines = list(pdf_text_lines(page))
        numbers = sorted((line for line in lines if _is_number(line)), key=lambda line: line['bbox'][1])
        body = [line for line in lines if not _is_number(line) and not _is_footer(page, line, page_number)]
        body_baselines = [max(span['origin'][1] for span in line['spans']) for line in body]
        assert numbers, f'No manuscript line numbers on page {page_number}'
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
