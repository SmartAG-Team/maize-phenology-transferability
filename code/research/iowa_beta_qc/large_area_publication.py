"""Integrate verified large-area diagnostics into one main Results subsection."""

from data_paths import release_directory

from simulation.provenance import verify_recorded_hash

from functools import lru_cache

from pathlib import Path

import json, shutil

from .data import BASE, sha

from .large_area import OUT

@lru_cache(maxsize=4)
def evidence(folder=OUT):
 folder=Path(folder)
 proof=json.loads((folder/'verification.json').read_text())
 if not proof.get('complete') or proof.get('frozen_fit_bundles_unchanged')!=12:
  raise ValueError('Independent large-area verification is required')
 for name,digest in proof['output_sha256'].items():
  if not verify_recorded_hash(folder / name, digest):raise ValueError('Large-area evidence changed: '+name)
 original=json.loads((folder/'analysis_verification.json').read_text())
 for name,digest in original['input_sha256'].items():
  if not verify_recorded_hash(name, digest):raise ValueError('Large-area input changed: '+name)
 names=['temperature_scores.csv','window_response_scores.csv','window_source_zone_scores.csv',
  'temperature_support_sensitivity.csv','agreement_scores.csv','temperature_family_availability.csv',
  'warming_policy_contrasts.csv','scenario_verification.json','sensitivity_verification.json','verification.json','protocol.json']
 return dict(complete=True,folder=str(folder),verified_original_model_bundles=12,model_refitting=False,
  independent_verification_sha256=sha(folder/'verification.json'),
  source_sha256={str(folder/name):sha(folder/name) for name in names})

def canonical_figures(base=BASE):
 """Restore the independently reproducible sensitivity figures, retaining lineage."""
 from .published_models import configure
 configure()
 evidence();base=release_directory(base);target=base/'figures';target.mkdir(parents=True,exist_ok=True)
 for old,new in [('fig1','fig17'),('fig2','fig16')]:
  for suffix in ['.png','.xlsx','_verification.json']:
   shutil.copy2(OUT/'figures'/(old+suffix),target/(new+suffix))
  caption=(OUT/'figures'/(old+'_caption.txt')).read_text()
  caption=caption.replace('Fig. '+old[3:]+'.','Fig. '+new[3:]+'.',1)
  (target/(new+'_caption.txt')).write_text(caption)
 from .ssp_figure import build as ssp_figure
 ssp_figure(base)
 from .validation_plots import selection_history,shared_errors,controlled_response
 selection_history(base);shared_errors(base);controlled_response(base)
 return dict(complete=True,source=str(OUT/'figures'),canonical=['fig15','fig16','fig17','figs2'],
  numerical_source='SSP projections and separately reproduced frozen-model sensitivity extension')
