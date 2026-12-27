"""Author-selected scope of the current three-model manuscript."""
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
EVIDENCE=ROOT/'data/simulation_results/earths_future_revision_20261101'
OUT=EVIDENCE/'three_model_revision'
PUBLICATION=EVIDENCE/'publication'
FAMILIES=('T','nonlinear_T','residual_MLP')
BETA_PAIR=('nonlinear_T','residual_MLP')
COMPARATORS=('T','residual_MLP')
NAMES={'T':'Linear thermal','nonlinear_T':'Beta thermal','residual_MLP':'Beta + MLP'}
ZONES=('ATN','NEM','ALS','CON','ATC','LUS','MDM','PAN','MDN','MDS')
