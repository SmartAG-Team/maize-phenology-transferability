"""Render supplied author-to-affiliation mappings in Word and PDF front matter."""

from html import escape

def affiliation_records(content):
    records = content.get('affiliations')
    if not records:
        return []
    ids = [str(record['id']) for record in records]
    if len(ids) != len(set(ids)):
        raise ValueError('Affiliation numbers must be unique')
    for author in content.get('author_details', []):
        if any(str(number) not in ids for number in author['affiliation_ids']):
            raise ValueError('Author affiliation number has no matching institution')
    return records

def marker(author):
    values = [str(number) for number in author['affiliation_ids']]
    if author.get('equal_contribution'):
        values.append('†')
    if author.get('corresponding'):
        values.append('*')
    return ','.join(values)

def equal_contribution_note(content):
    names = [author['name'] for author in content.get('author_details', [])
             if author.get('equal_contribution')]
    if names:
        return '† ' + ' and '.join(names) + ' contributed equally to this work and share first authorship.'

def word_authors(document, content):
    paragraph = document.add_paragraph()
    if not content.get('author_details'):
        paragraph.add_run(content['author'])
        return paragraph
    affiliation_records(content)
    for index, author in enumerate(content['author_details']):
        if index:
            paragraph.add_run(', ')
        paragraph.add_run(author['name'])
        if marker(author):
            paragraph.add_run(marker(author)).font.superscript = True
    return paragraph

def word_affiliations(document, content):
    records = affiliation_records(content)
    if not records:
        return [document.add_paragraph(content['affiliation'])]
    paragraphs = []
    for record in records:
        paragraph = document.add_paragraph()
        paragraph.add_run(str(record['id'])).font.superscript = True
        paragraph.add_run(' ' + record['text'])
        paragraphs.append(paragraph)
    if note := equal_contribution_note(content):
        paragraphs.append(document.add_paragraph(note))
    return paragraphs

def pdf_authors(content):
    if not content.get('author_details'):
        return escape(content['author'])
    affiliation_records(content)
    return ', '.join(escape(author['name']) +
                     ('<super>' + escape(marker(author)) + '</super>' if marker(author) else '')
                     for author in content['author_details'])

def pdf_affiliations(content):
    records = affiliation_records(content)
    if not records:
        return [escape(content['affiliation'])]
    lines = ['<super>' + escape(str(record['id'])) + '</super> ' + pdf_text(record['text'])
             for record in records]
    if note := equal_contribution_note(content):
        lines.append(pdf_text(note))
    return lines

def pdf_text(value):
    text = escape(value)
    if any('\u3400' <= char <= '\u9fff' for char in value):
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.cidfonts import UnicodeCIDFont
        if 'STSong-Light' not in pdfmetrics.getRegisteredFontNames():
            pdfmetrics.registerFont(UnicodeCIDFont('STSong-Light'))
        text = ''.join('<font name="STSong-Light">' + char + '</font>'
                       if '\u3400' <= char <= '\u9fff' else char for char in text)
    return text
