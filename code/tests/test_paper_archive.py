"""Recorded paper hashes remain verifiable after canonical path consolidation."""
import hashlib
import json
from zipfile import ZipFile


def test_consolidated_paper_hash_reads_exact_prior_copy(tmp_path, monkeypatch):
    from simulation import provenance
    payload=b'prior paper bytes\x00\xff'
    digest=hashlib.sha256(payload).hexdigest()
    relative='data/simulation_results/iowa_beta_qc_20261029/paper/archive_test_prior.pdf'
    canonical='paper/archive_test_prior.pdf'
    archive=tmp_path/'unique_prior_copies.zip'
    with ZipFile(archive,'w') as zipped:zipped.writestr(relative,payload)
    index=dict(archive=archive.name,archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
        files=[dict(original=relative,canonical=canonical,bytes=len(payload),sha256=digest,
                    retention='archived_original')])
    (tmp_path/'index.json').write_text(json.dumps(index))
    monkeypatch.setattr(provenance,'PAPER_ARCHIVE',tmp_path,raising=False)
    if hasattr(provenance,'_paper_consolidation_index'):provenance._paper_consolidation_index.cache_clear()
    try:
        assert provenance.verify_recorded_hash(relative,digest)
        assert provenance.verify_recorded_hash(relative.replace('simulation_results','results'),digest)
        assert provenance.verify_recorded_hash(canonical,digest)
        assert not (provenance.ROOT/canonical).exists()
        # A replacement container cannot validate modified member bytes.
        with ZipFile(archive,'w') as zipped:zipped.writestr(relative,b'x'*len(payload))
        index['archive_sha256']=hashlib.sha256(archive.read_bytes()).hexdigest()
        (tmp_path/'index.json').write_text(json.dumps(index))
        provenance._paper_consolidation_index.cache_clear()
        assert not provenance.verify_recorded_hash(relative,digest)
    finally:
        if hasattr(provenance,'_paper_consolidation_index'):provenance._paper_consolidation_index.cache_clear()
