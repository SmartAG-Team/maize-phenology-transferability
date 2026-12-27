"""Short caption titles, retaining panel descriptions and source attribution."""

import re

import html

TITLES = {
    'fig1': 'Research question and study design',
    'fig2': 'Observation coverage and sowing dates',
    'fig3': 'Harmonization of phenological observations',
    'fig4': 'European Environmental Zones',
    'fig5': 'Phenological model structures',
    'fig6': 'Model performance across validation settings',
    'fig7': 'MAE across Iowa stages under spatial validation',
    'fig8': 'Bias across Iowa stages under spatial validation',
    'fig9': 'Changes in performance during later periods',
    'fig10': 'Flowering-to-milk temperature exposure in Germany',
    'fig11': 'Regional model performance relative to beta thermal',
    'fig12': 'Regional MAE and bias',
    'fig13': 'Observation-specific errors and stage-interval decomposition',
    'fig14': 'Development-window position and duration errors',
    'fig15': 'Phenological responses under SSP climate scenarios',
    'fig16': 'Shared errors despite agreement among models',
    'fig17': 'Temperature responses and climate-reference inputs',
    'fig18': 'MAE at observation locations',
    'fig19': 'Historical heat exposure across Europe',
    'figs1': 'Thermal response functions',
    'figs2': 'Model selection within calibration data',
    'figs3': 'Distributions of prediction errors',
}

CANONICAL_TITLES = dict(TITLES)

from .presentation import FIGURE_MAP

TITLES = {new: CANONICAL_TITLES[old] for old, new in FIGURE_MAP.items()
          if old in CANONICAL_TITLES}

def caption_parts(stem, raw, *, canonical=False):
    """Return a bold opening sentence and its complete explanatory caption."""
    raw = raw.strip()
    titles = CANONICAL_TITLES if canonical else TITLES
    if stem not in titles: return '', raw
    match = re.match(r'^(Fig\.\s*S?\d+\.)\s*(.*)$', raw, re.S)
    if not match: raise ValueError('Expected a numbered figure caption: ' + stem)
    opening = match[1] + ' ' + titles[stem] + '.'
    body = match[2]
    if body.startswith(titles[stem] + '.'):
        remainder = body[len(titles[stem]) + 1:].strip()
    elif stem == 'fig4':
        remainder = body.replace('European Environmental Zones (EnZ; EnS v8; Metzger, 2018) represented by qualified weather cells.',
            'Qualified weather cells represent EnS v8 zones (Metzger, 2018).', 1)
    elif stem in ['fig9', 'fig11', 'figs1']:
        remainder = body
    elif stem == 'fig12':
        # These captions introduce the first panels before their first full stop.
        marker = re.search(r'\(a(?:[–-][ef])?\)', body)
        if marker is None: raise ValueError('Missing panel description: ' + stem)
        remainder = body[marker.start():]
        if stem == 'fig12': remainder = remainder.replace('(a–f) MAE; (g–l) signed bias.',
            '(a–f) Spatial-test MAE; (g–l) signed bias, in days.', 1)
    elif stem == 'figs2':
        remainder = body.replace('Source-validation optimization budgets selected for ',
            'Source-validation optimization budgets for ', 1)
    elif stem == 'figs3':
        remainder = body
    else:
        remainder = body.split('. ', 1)[1] if '. ' in body else ''
    return opening, remainder

def caption_text(stem, raw):
    title, description = caption_parts(stem, raw)
    return ' '.join(value for value in (title, description) if value)

def caption_markup(stem, raw):
    title, description = caption_parts(stem, raw)
    return ('<b>' + html.escape(title) + '</b> ' if title else '') + html.escape(description)
