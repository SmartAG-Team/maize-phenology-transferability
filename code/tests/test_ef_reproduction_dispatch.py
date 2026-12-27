"""The repository entrypoint reconstructs the selected active manuscript revision."""

import json
import reproduce


def test_current_revision_selects_its_reproduction_workflow(tmp_path):
    paper=tmp_path/'paper';paper.mkdir()
    path=paper/'article_content.json'
    path.write_text(json.dumps({'revision':'earths_future_revision_20261101'}))
    assert reproduce.workflow_module(tmp_path)=='research.earths_future_revision.reproduce'
    path.write_text(json.dumps({'study_version':'iowa_beta_qc_20261029'}))
    assert reproduce.workflow_module(tmp_path)=='research.iowa_beta_qc.reproduce'


def test_archived_original_forcing_remains_verifiable_after_hdf5_consolidation():
    from data_paths import dataset_file
    from simulation.common.data import BASE
    from research.earths_future_revision.reproduce import verify_dependency
    manifest=json.loads(dataset_file(BASE,'manifest.json').read_text())
    digest=manifest['output_sha256']['native_inputs.npz']
    path=dataset_file(BASE,'native_inputs.npz')
    assert verify_dependency(path,digest,allow_archived=True)
    assert not verify_dependency(path,'0'*64,allow_archived=True)
