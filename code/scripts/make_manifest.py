"""Explicitly refresh the local integrity manifest after intentional source edits."""

from pathlib import Path

import hashlib, json

ROOT=Path(__file__).resolve().parents[2]

target=ROOT/'manifest.json'

metadata=json.loads(target.read_text()) if target.exists() else dict(schema_version=1,kind='complete_local_paper_reproduction_folder')

files=[]

for p in sorted(ROOT.rglob('*')):
    rel=p.relative_to(ROOT)
    if not p.is_file() or any(x in rel.parts for x in ['outputs','.venv','__pycache__','.pytest_cache','.DS_Store']) or p.name.startswith('~$') or p==target:continue
    assert not p.is_symlink() and p.stat().st_nlink==1,p
    h=hashlib.sha256()
    with p.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    files.append(dict(path=str(rel),bytes=p.stat().st_size,sha256=h.hexdigest()))

metadata['files']=files;target.write_text(json.dumps(metadata,indent=2)+'\n');print(json.dumps(dict(frozen_files=len(files),bytes=sum(r['bytes'] for r in files))))
