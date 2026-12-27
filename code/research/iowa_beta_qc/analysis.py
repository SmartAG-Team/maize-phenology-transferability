"""Day-based post-fit analysis for the corrected nonlinear-baseline release."""

from data_paths import release_directory

from pathlib import Path

import argparse

import json

from . import STAGES, VERSION

from .data import BASE, sha

from .day_metrics import run as day_metrics

from .regional_metrics import run as regional_metrics

from simulation.runner import dump

def run(base=BASE, replicates=2000):
    """Validate every declared fit and generate pooled day-metric evidence.

    This entrypoint requires the complete declared design and emits no ordinal
    performance metrics. Missing or mismatched fitted artifacts stop analysis.
    """
    base = release_directory(base)
    days = day_metrics(base, replicates=replicates)
    regional = regional_metrics(base)
    summary = dict(complete=days['complete'], version=VERSION,
        completed_cases=days['completed_cases'], expected_cases=days['expected_cases'],
        missing_cases=days['missing_cases'], bootstrap_replicates=replicates,
        bootstrap_unit='Whole weather-grid location; all years, stages and sources resampled together',
        primary_metric='Observation-level temporal MAE in days on common finite support across all five families',
        primary_sources='DWD and C2D2 pooled; source retained for diagnostic provenance',
        bias_sign='Positive means predicted development is late; negative means it is early',
        residual_baseline_family='nonlinear_T',
        residual_baseline_response='beta',
        C2D2_dates_are_not_onset_dates=True,
        C2D2_metric='Signed distance to the closed predicted stage interval; zero means temporal compatibility',
        stage_order=list(STAGES),
        uncertainty='Conditional on fixed fitted models and folds; no multiplicity adjustment or refitting uncertainty',
        stratum_intervals='EN strata have point estimates only',
        published_environmental_zones='European Environmental Stratification; release-local cell assignments when available',
        release_observations=days['release_observations'], reference_cells=days['reference_cells'],
        implementation_sha256=sha(Path(__file__)),
        regional_comparison='Within each EN and protocol, richer model minus T and nonlinear_T on identical six-family common-finite support',
        outputs={**days['output_sha256'], **regional['output_sha256'],
            'regional_summary.json': sha(base / 'analysis/regional_summary.json'),
            'day_summary.json': sha(base / 'analysis/day_summary.json')})
    dump(base / 'analysis/summary.json', summary)
    print(json.dumps(dict(complete=summary['complete'], cases=summary['completed_cases'],
        release_observations=summary['release_observations'])), flush=True)
    return summary

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=BASE)
    parser.add_argument('--bootstrap', '--replicates', dest='replicates', type=int, default=2000)
    args = parser.parse_args()
    run(args.output, args.replicates)
