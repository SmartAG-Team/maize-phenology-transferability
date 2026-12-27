"""Five-model profile for the latest paper."""

from data_paths import release_directory

from pathlib import Path

import json

from model.common.schema import FAMILIES

from simulation.provenance import verify_recorded_hash

from .data import BASE

def configure():
    from . import figures
    figures.FAMILIES = FAMILIES
    figures.NAMES = {key: value for key, value in figures.NAMES.items() if key in FAMILIES}

def evidence(base=BASE):
    path = release_directory(base) / 'publication_model_selection.json'
    proof = json.loads(path.read_text())
    if not proof['complete'] or any(not verify_recorded_hash(path, digest) for path, digest in proof['source_sha256'].items()):
        raise ValueError('Five-model publication selection is unverified')
    return proof

verify_selection = evidence


def retained_rows(frame):
    """Select the five published model rows from an immutable numerical archive."""
    return frame.loc[frame.family.isin(FAMILIES)].copy()
