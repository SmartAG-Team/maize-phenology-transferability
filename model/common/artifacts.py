"""Checksum helper for portable fitted artifacts."""
import hashlib
from pathlib import Path
from data_paths import resolve_legacy_path


def sha(path):
    with resolve_legacy_path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()
