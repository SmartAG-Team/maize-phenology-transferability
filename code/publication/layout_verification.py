"""Verify first-citation placement and native geometry in the actual documents."""

import re

import unicodedata

def normalized(text):return re.sub(r'\s+','',unicodedata.normalize('NFKC',text))
