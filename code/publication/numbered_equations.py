"""Conventional vector cases and editable, explicitly sized Word mathematics."""

from docx.oxml import OxmlElement

from docx.oxml.ns import qn

from docx.shared import Pt

from publication.equation_layout import Equation, parse, font_name

from publication import document_style as render

from publication.equations import elem, delimiter

def word_equation(document, number, expression):
    """Keep Word's native fractions, limits and cases editable at 12 pt."""
    render.equation(document, number, expression)
    paragraph = document.paragraphs[-1]
    paragraph.paragraph_format.space_before = Pt(6)
    paragraph.paragraph_format.space_after = Pt(6)
    for value in paragraph.runs:
        value.font.size = Pt(12)
    for value in paragraph._p.findall('.//' + qn('m:r')):
        properties = OxmlElement('w:rPr')
        for name in ('sz', 'szCs'):
            size = OxmlElement('w:' + name)
            size.set(qn('w:val'), '24')
            properties.append(size)
        value.insert(1 if value.find(qn('m:rPr')) is not None else 0, properties)

def cases(rows):
    """A left brace encloses a two-column native Office Math matrix."""
    alignment = elem('mcJc')
    alignment.set(qn('m:val'), 'left')
    count = elem('count')
    count.set(qn('m:val'), '2')
    properties = elem('mPr', elem('mcs', elem('mc', elem('mcPr', count, alignment))))
    matrix = elem('m', properties, *[elem('mr', *[elem('e', *cell) for cell in row]) for row in rows])
    return delimiter([matrix], '{', '')

class CasesEquation(Equation):
    """Three response branches share one scalable brace and one equation tag."""
    def __init__(self, number):
        super().__init__([
            r'T-8', r'\frac{22(44-T)}{14}', r'0',
        ], number)
        self.conditions = [parse(value) for value in
            [r'8\leq T\leq30', r'30<T<44', r'\mathrm{otherwise}']]
        self.lhs = parse(r'r(T)=')

    def wrap(self, width, height):
        super().wrap(width, height)
        self.value_width = max(row.width for row in self.rows)
        self.case_width = self.value_width + 20 + max(row.width for row in self.conditions)
        self.expression_width = self.lhs.width + 18 + self.case_width
        if self.expression_width > width - 38:
            raise ValueError('Cases exceed native text width: ' + self.number)
        return width, self.height

    def draw(self):
        # Reuse the same MathText glyphs and vector rules as ordinary equations.
        def draw_row(row, left, baseline):
            for font, size, code, *position in row.glyphs:
                x, y = position[-2:]
                self.canv.setFont(font_name(font.fname), size)
                self.canv.drawString(left + x, baseline + y, chr(code))
            for x, y, width, height in row.rects:
                self.canv.rect(left + x, baseline + y, width, height, fill=1, stroke=0)

        left = (self.width - 38 - self.expression_width) / 2
        draw_row(self.lhs, left, self.height / 2 - self.lhs.height / 2 + self.lhs.depth)
        brace_x = left + self.lhs.width + 4
        bottom, top = 2, self.height - 2
        middle = self.height / 2
        path = self.canv.beginPath()
        path.moveTo(brace_x + 8, top)
        path.curveTo(brace_x, top, brace_x + 6, middle + 4, brace_x, middle)
        path.curveTo(brace_x + 6, middle - 4, brace_x, bottom, brace_x + 8, bottom)
        self.canv.setLineWidth(.7)
        self.canv.drawPath(path)
        row_top = top
        for row, condition in zip(self.rows, self.conditions):
            baseline = row_top - row.height + row.depth
            draw_row(row, brace_x + 14, baseline)
            draw_row(condition, brace_x + 14 + self.value_width + 20, baseline)
            row_top -= row.height + 8
        self.canv.setFont('Article', 12)
        self.canv.drawRightString(self.width, self.height / 2 - 4, self.number)
        # Match Equation's exclusion from prose line numbering.
        from collections import defaultdict
        if not hasattr(self.canv, '_manuscript_table_regions'):
            self.canv._manuscript_table_regions = defaultdict(list)
        x, y = self.canv.absolutePosition(0, 0)
        page_height = self.canv._pagesize[1]
        self.canv._manuscript_table_regions[self.canv.getPageNumber()].append(
            (x, page_height-y-self.height-1, x+self.width, page_height-y+1))

def pdf_equation(rows, number, *, publication_override=False):
    """Honor explicit formula rows; retain conventional legacy cases by default."""
    return CasesEquation(number) if str(number) == 'S2' and not publication_override else Equation(rows, number)
