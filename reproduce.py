"""Offline verification and reconstruction for the latest manuscript."""
from pathlib import Path
import hashlib
import json
import sys
ROOT = Path(__file__).resolve().parent
if str(ROOT / 'code') not in sys.path:
    sys.path.insert(0, str(ROOT / 'code'))


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify_manifest(path=ROOT/'manifest.json'):
    manifest=json.loads(path.read_text())
    for r in manifest['files']:
        p=ROOT/r['path']
        if (not p.resolve().is_relative_to(ROOT) or not p.is_file() or p.is_symlink()
                or p.stat().st_size != r['bytes'] or sha(p) != r['sha256']):
            raise ValueError('Missing or changed manifest file: ' + r['path'])
    print(json.dumps(dict(integrity_passed=True,files=len(manifest['files']))),flush=True)
    return len(manifest['files'])


def workflow_module(root=ROOT):
    content=Path(root)/'paper/article_content.json'
    if content.is_file():
        article = json.loads(content.read_text())
        if (article.get('revision') == 'earths_future_revision_20261101' or
                article.get('publication_scope_revision') == 'two_model_revision_20261113'):
            return 'research.earths_future_revision.reproduce'
    return 'research.iowa_beta_qc.reproduce'


def main():
    from importlib import import_module
    import_module(workflow_module()).main()


if __name__ == '__main__':
    main()
