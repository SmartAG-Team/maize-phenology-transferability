"""Shared stage schema and the five retained model identifiers."""
STAGES = ('VE', *[f'V{i}' for i in range(1, 10)], 'VT', *[f'R{i}' for i in range(1, 7)])
N_STAGES = len(STAGES)
VERSION = 'iowa_beta_qc_20261029'
DATA_SCHEMA = 'Iowa17'
FAMILIES = ('T', 'nonlinear_T', 'residual_RF', 'residual_MLP', 'thermal_transformer')
PRIMARY_FAMILIES = FAMILIES
MODEL_FOLDERS = dict(zip(FAMILIES, ('linear_thermal', 'beta_thermal', 'random_forest', 'mlp', 'transformer')))
