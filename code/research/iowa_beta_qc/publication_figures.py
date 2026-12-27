"""Reproduce the active five-model, pooled-calibration publication figures."""

from data_paths import release_directory

from pathlib import Path

import argparse

from .data import BASE

from .published_models import configure

def build(base=BASE):
    configure()
    from . import figures as f
    from .coverage_figures import figure2,figure3
    from .day_figures import overall,stages,zone_maps,residual_distributions
    from .insight_figures import assessment
    from .europe_exposure_figure import build as exposure
    from .thermal_time_figure import build as thermal
    from .large_area_publication import canonical_figures
    from .scientific_graphical_abstract import build as graphical
    from .site_accuracy_figure import build as site_map
    from .model_structure_figure import build as models
    steps=[f.figure1,figure2,figure3,f.figure4,models,overall,stages,
        lambda b:stages(b,True),zone_maps,residual_distributions,assessment,
        exposure,thermal,canonical_figures,site_map,graphical]
    for step in steps:
        print('Building',step.__name__,flush=True);step(release_directory(base))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=BASE)
    build(parser.parse_args().output)
