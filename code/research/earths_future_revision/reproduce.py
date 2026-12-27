"""Reconstruct and verify the current Earth’s Future revision without new fitting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import os
import subprocess
import sys

from .figures import ROOT,EVIDENCE
from .manuscript_revision import PAPER
from .verification import sha,verify_revision

REVIEW_COLD_OUTPUTS = (
    'temperature_pulse_summary.csv',
    'temperature_pulse_feature_groups.csv',
    'temperature_pulse_replay_checks.csv',
)

def recorded_path(name, *, output_base=None, proof_base=None):
    """Resolve absolute, repository-relative and proof-local recorded filenames."""
    path = Path(name)
    anchors = ('data', 'code', 'model', 'simulation', 'paper', 'docs')
    if '..' in path.parts:
        raise ValueError('Invalid path in evidence receipt: ' + str(name))
    if path.is_absolute():
        if path.is_relative_to(ROOT):
            return ROOT / path.relative_to(ROOT)
        for index, part in enumerate(path.parts):
            if part in anchors:
                return ROOT.joinpath(*path.parts[index:])
        if path.name in ('data_paths.py', 'reproduce.py'):
            return ROOT / path.name
        raise ValueError('No repository-relative path in evidence receipt: ' + str(name))
    if path.parts and path.parts[0] in anchors:
        return ROOT / path
    local_base = output_base if output_base is not None else proof_base
    if local_base is not None:
        local = Path(local_base) / path
        if output_base is not None or local.exists():
            return local
    return ROOT / path


def verify_dependency(path,digest,*,allow_archived=False):
    path=Path(path)
    if path.is_file() and sha(path)==digest:return True
    if allow_archived:
        from simulation.provenance import verify_recorded_hash
        return verify_recorded_hash(path,digest)
    return False


def _hash_bindings(value):
    """Read mapping receipts and explicit filename/hash records without guessing."""
    if isinstance(value, dict):
        for name, digest in value.items():
            yield name, digest['sha256'] if isinstance(digest, dict) else digest
    elif isinstance(value, list):
        for record in value:
            name = record.get('path', record.get('filename', record.get('name')))
            if not name or 'sha256' not in record:
                raise ValueError('Hash receipts require a filename and SHA256')
            yield name, record['sha256']
    elif value:
        raise ValueError('Hash receipts must identify their filenames')


def verify_evidence():
    from .two_model_config import HIST, CLIMATE
    from .two_model_weather import WEATHER
    from .two_model_cold_diagnostics import OUT as COLD
    from .yield_sensitivity import EVIDENCE_FILES, OUTPUT as YIELD, verify_outputs
    records, count = {}, 0
    for path in (HIST / 'verification.json', CLIMATE / 'verification.json',
                 WEATHER / 'verification.json', COLD / 'verification.json'):
        proof = json.loads(path.read_text())
        if not proof.get('complete'):
            raise ValueError('Incomplete evidence: ' + str(path))
        cold_replay = path.parent == COLD
        if cold_replay and not set(REVIEW_COLD_OUTPUTS) <= proof['output_sha256'].keys():
            raise ValueError('Incomplete temperature replay evidence: ' + str(path))
        checked = 0
        for field in ('source_sha256', 'input_sha256', 'code_sha256', 'output_sha256'):
            for filename, digest in _hash_bindings(proof.get(field, {})):
                output = field == 'output_sha256'
                if cold_replay and output and Path(filename).name not in REVIEW_COLD_OUTPUTS:
                    continue
                target = recorded_path(filename, output_base=path.parent if output else None,
                    proof_base=path.parent)
                if not verify_dependency(target, digest, allow_archived=not output):
                    raise ValueError('Changed numerical evidence or dependency: ' + str(target))
                checked += 1
        records[str(path.relative_to(EVIDENCE))] = dict(complete=True,
            checked_hashes=checked, sha256=sha(path))
        count += checked
    verify_outputs()
    yield_receipt = YIELD / 'verification.json'
    records[str(yield_receipt.relative_to(EVIDENCE))] = dict(complete=True,
        checked_hashes=len(EVIDENCE_FILES), sha256=sha(yield_receipt))
    count += len(EVIDENCE_FILES)
    return dict(complete=True, published_families=['T', 'linear_MLP'],
        checked_hashes=count, domains=records)


def reconstruct_metrics(*, force=False):
    """Recalculate scoped evidence from saved fits, without calibration or downloads."""
    from .two_model_statistics import prepare as prepare_history
    from .two_model_climate import prepare as prepare_climate
    from .two_model_weather import prepare as prepare_weather
    prepare_history(force=force)
    prepare_climate(force=force)
    prepare_weather(force=force)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['all','verify','metrics','figures','paper','tests']:
        parser.add_argument('--'+name,action='store_true')
    parser.add_argument('--no-archives',action='store_true',help='Document-only rebuild; retain existing ZIP archives')
    args=parser.parse_args()
    review_manifest = ROOT / 'review_manifest.json'
    if review_manifest.is_file():
        from reproduce import verify_manifest
        verify_manifest(review_manifest)
    if args.all or args.metrics:reconstruct_metrics(force=review_manifest.is_file())
    rebuilt=args.all or args.figures or args.paper
    if rebuilt:
        from .delivery import render,complete_delivery
        render();complete_delivery(archives=not args.no_archives)
    if args.all or args.tests:
        subprocess.run([sys.executable,'-m','pytest','-q'],cwd=ROOT,check=True)
    proof=verify_evidence()
    publication=verify_revision(PAPER,EVIDENCE)
    from .two_model_audit import REVIEW_DOCUMENTS, verify_publication
    review_options = {'document_stems': REVIEW_DOCUMENTS} if review_manifest.is_file() else {}
    scope = verify_publication(PAPER, write=False, **review_options)
    result=dict(complete=True,numerical_evidence=proof,figure_bundles=len(publication['figures']),
        abstract_words=publication['abstract_words'],selected_model_scope=scope,
        rebuilt_documents=bool(rebuilt),new_fitting=False)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
