"""A complete regional display includes both thermal models and every learner."""

import pandas as pd

import pytest

from simulation.calibration import FAMILIES

from research.iowa_beta_qc.regional_metrics import contrasts

from research.iowa_beta_qc.presentation import FIGURE_MAP, PLOTTING_FIGURES

def evidence():
 return pd.DataFrame([dict(protocol='spatial',en_zone='ATC',family=f,metric=m,value=float(j+1),observations=20,locations=3)
  for j,f in enumerate(FAMILIES) for m in ['mae_days','bias_days']])

def test_full_regional_comparison_includes_linear_and_exact_beta_zero():
 frame=contrasts(evidence(),families=FAMILIES)
 q=frame[frame.baseline.eq('nonlinear_T')]
 assert set(q.family)==set(FAMILIES) and len(q)==10
 assert q.loc[q.family.eq('nonlinear_T'),'value'].eq(0).all()
 assert q.loc[q.family.eq('T'),'value'].eq(-1).all()
 assert len(contrasts(evidence()))==12

def test_regional_rows_cannot_compare_different_observations():
 frame=evidence();frame.loc[0,'observations']=19
 with pytest.raises(ValueError,match='identical'):contrasts(frame,families=FAMILIES)

def test_redundant_temporal_display_is_retired_and_maps_renumbered():
 assert 'fig9' not in FIGURE_MAP and FIGURE_MAP['fig12']=='figs7'
 assert 'fig11' not in FIGURE_MAP and FIGURE_MAP['fig13']=='figs9'
 assert FIGURE_MAP['fig18']=='fig6' and FIGURE_MAP['fig19']=='fig7'
 assert 'fig10' not in FIGURE_MAP and 'fig14' not in FIGURE_MAP
 assert len(PLOTTING_FIGURES)==18 and FIGURE_MAP['fig15']=='fig8' and 'fig16' not in FIGURE_MAP
 assert FIGURE_MAP['fig7']=='fig5' and FIGURE_MAP['fig17']=='figs8'
