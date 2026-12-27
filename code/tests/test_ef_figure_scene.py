"""The structural diagram binds all five source implementations in a fresh process."""

import json

from research.iowa_beta_qc.model_structure_figure import build


def test_model_diagram_exports_actual_source_bindings(tmp_path):
    build(tmp_path)
    proof=json.loads((tmp_path/'figures/fig5_verification.json').read_text())
    paths=proof['source_files']
    for model in ['linear_thermal','beta_thermal','random_forest','mlp','transformer']:
        assert any(path.endswith('/model/'+model+'/model.py') for path in paths)
    assert proof['stage_outputs']==17
    assert proof['all_diagram_text_collision_checked']
