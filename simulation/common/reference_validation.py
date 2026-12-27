"""Independent comparison with the original archived maize thermal function."""
import ast
import numpy as np
from model.common.reference import CONFIG
from simulation.provenance import source_bytes


def reference_rate(mean_temperature):
    path = 'code/research/iowa_beta_qc/vendor/open_crop_model/crops/maize/phenology.py'
    tree = ast.parse(source_bytes(path).decode())
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == '_compute_maize_gdd')
    namespace = {'np': np, 'CONFIG': CONFIG}
    exec(compile(ast.Module(body=[function], type_ignores=[]), path, 'exec'), namespace)
    return namespace['_compute_maize_gdd'](np.asarray(mean_temperature, float))
