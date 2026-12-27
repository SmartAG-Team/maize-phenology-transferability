"""Versioned point-code curation of source-tagged European Iowa observations."""

EXCLUDED_STAGES = frozenset(['PRE', 'POST', *[f'V{i}' for i in range(10, 19)]])
