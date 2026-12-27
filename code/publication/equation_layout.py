"""Vector mathematical notation for the PDF, alongside editable Word equations."""

from functools import lru_cache

from collections import defaultdict

import hashlib

from matplotlib.font_manager import FontProperties

from matplotlib.mathtext import MathTextParser

from reportlab.pdfbase import pdfmetrics

from reportlab.pdfbase.ttfonts import TTFont

from reportlab.platypus import Flowable

@lru_cache(maxsize=32)
def parse(expression):
    return MathTextParser('path').parse('$' + expression + '$', dpi=72,
        prop=FontProperties(size=12, math_fontfamily='dejavuserif'))

@lru_cache(maxsize=32)
def font_name(path):
    name = 'JointMath_' + hashlib.sha256(path.encode()).hexdigest()[:12]
    pdfmetrics.registerFont(TTFont(name, path))
    return name

class Equation(Flowable):
    def __init__(self, rows, number):
        super().__init__()
        self.rows = [parse(row) for row in rows]
        self.number = f'({number})'
        self.spaceBefore = self.spaceAfter = 5

    def wrap(self, width, height):
        self.width = width
        self.height = sum(row.height for row in self.rows) + 8 * (len(self.rows) - 1) + 4
        if max(row.width for row in self.rows) > width - 38:
            raise ValueError('Equation exceeds native text width: ' + self.number)
        return width, self.height

    def draw(self):
        top = self.height - 2
        for row in self.rows:
            baseline = top - row.height + row.depth
            left = (self.width - 38 - row.width) / 2
            for glyph in row.glyphs:
                font, size, code, *position = glyph
                x, y = position[-2:]
                self.canv.setFont(font_name(font.fname), size)
                self.canv.drawString(left + x, baseline + y, chr(code))
            for x, y, width, height in row.rects:
                self.canv.rect(left + x, baseline + y, width, height, fill=1, stroke=0)
            top -= row.height + 8
        self.canv.setFont('Article', 12)
        self.canv.drawRightString(self.width, self.height / 2 - 4, self.number)
        # Mathematical indices use several baselines; keep them out of the
        # manuscript prose-line numbering, as with table cells.
        regions = getattr(self.canv, '_manuscript_table_regions', None)
        if regions is None:
            regions = self.canv._manuscript_table_regions = defaultdict(list)
        left, bottom = self.canv.absolutePosition(0, 0)
        page_height = self.canv._pagesize[1]
        regions.setdefault(self.canv.getPageNumber(), []).append(
            (left, page_height - bottom - self.height - 1, left + self.width, page_height - bottom + 1))
