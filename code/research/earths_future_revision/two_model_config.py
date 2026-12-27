"""Publication scope approved13November2026: a frozen linear base and learned residuals."""
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
EVIDENCE=ROOT/'data/simulation_results/earths_future_revision_20261101'
TRIAL=ROOT/'data/simulation_results/linear_mlp_trial_20261113'
OUT=EVIDENCE/'two_model_revision_20261113'
HIST=OUT/'historical'
CLIMATE=OUT/'climate'
PUBLICATION=EVIDENCE/'publication'
FAMILIES=('T','linear_MLP')
NAMES={'T':'Linear thermal','linear_MLP':'Linear + MLP'}
COLORS={'T':'#0072B2','linear_MLP':'#A94C8D'}
ZONES=('ATN','NEM','ALS','CON','ATC','LUS','MDM','PAN','MDN','MDS')
PLAN=ROOT/'docs/superpowers/plans/2026-11-13-two-model-results-plan.md'
