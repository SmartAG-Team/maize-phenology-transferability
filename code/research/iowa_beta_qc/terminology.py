"""Publication terminology; frozen data keys retain their original schema."""

import re

_PHRASES = [
    (r'\bstages[- ]at[- ]visits?\b', 'growth stage assessments'),
    (r'\bstage[- ]at[- ]visits?\b', 'growth stage assessment'),
    (r'\bstages? at visits\b', 'growth stage assessments'),
    (r'\bstage[- ]visits\b', 'growth stage assessments'),
    (r'\bstage[- ]visit\b', 'growth stage assessment'),
    (r'\bvisit[- ]stage\b', 'growth stage assessment'),
    (r'\bvisit observations\b', 'growth stage assessments'),
    (r'\bvisits\b', 'growth stage assessments'),
    (r'\bvisit\b', 'growth stage assessment'),
]

def paper_language(text):
    """Replace prose only, preserving source variable names with underscores."""
    for pattern, replacement in _PHRASES:
        def replace(match):
            return replacement.capitalize() if match.group()[0].isupper() else replacement
        text = re.sub(pattern, replace, text, flags=re.IGNORECASE)
    text = re.sub(r'\bgrowth stage assessment stages\b','growth stage assessments',text)
    text = re.sub(r'\bdate-and-growth stage assessment loss\b','joint calibration loss',text)
    return text

def paper_content(value):
    """Normalize human-readable values without renaming scientific data keys."""
    if isinstance(value, str): return paper_language(value)
    if isinstance(value, list): return [paper_content(item) for item in value]
    if isinstance(value, tuple): return tuple(paper_content(item) for item in value)
    if isinstance(value, dict): return {key: paper_content(item) for key,item in value.items()}
    return value
