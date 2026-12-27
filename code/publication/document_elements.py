"""An evidence-bound article on annual-temperature transfer and weather inputs."""

import html

from matplotlib import font_manager

from reportlab.pdfbase import pdfmetrics

from reportlab.pdfbase.ttfonts import TTFont

from reportlab.platypus import BaseDocTemplate, PageTemplate, Frame, Paragraph, PageBreak, TableStyle, KeepTogether

from reportlab.lib.styles import ParagraphStyle

from reportlab.lib.pagesizes import A4

from reportlab.lib.enums import TA_JUSTIFY

from reportlab.lib import colors

from docx.shared import Cm, Pt

from publication import document_style as render

from publication.layout import InlineFigure

from author_affiliations import word_authors, word_affiliations, pdf_authors, pdf_affiliations

from manuscript_line_numbers import configure_word_line_numbers, suppress_word_line_numbers, ManuscriptTable

TABLE1_HEADERS=['Stage name','BBCH','Observations','Sites']

TABLE1_CAPTION='Table 1. Observed maize phenological stages. Sites can contribute observations to multiple stages.'
