"""Within-EN contrasts of richer models against both global thermal models."""

from data_paths import release_directory

from pathlib import Path

import argparse

import json

import pandas as pd

from . import VERSION

from .data import BASE, sha

from simulation.calibration import FAMILIES

from simulation.runner import dump

BASELINES = ('T', 'nonlinear_T')

RICH_MODELS = ('residual_RF', 'residual_MLP', 'thermal_transformer')

METRICS = ('mae_days', 'bias_days')

def contrasts(day_en, *, families=RICH_MODELS):
    """Subtract shared-support EN means; retain absolute values and denominators."""
    selected = day_en[day_en.metric.isin(METRICS)]
    rows = []
    for (protocol, zone, metric), q in selected.groupby(['protocol', 'en_zone', 'metric'], sort=True):
        if len(q) != len(FAMILIES) or set(q.family) != set(FAMILIES):
            raise ValueError('Every EN metric requires exactly one row for each of the five families')
        if q.observations.nunique() != 1 or q.locations.nunique() != 1:
            raise ValueError('Regional model comparisons require identical common-finite observation and location counts')
        scores = q.set_index('family')
        for family in families:
            for baseline in BASELINES:
                model_value = float(scores.loc[family, 'value'])
                baseline_value = float(scores.loc[baseline, 'value'])
                rows.append(dict(protocol=protocol, en_zone=zone, family=family,
                    baseline=baseline, metric=metric, value=model_value - baseline_value,
                    difference_is='model_minus_baseline', model_value=model_value,
                    baseline_value=baseline_value, observations=int(q.observations.iloc[0]),
                    locations=int(q.locations.iloc[0])))
    columns = ['protocol', 'en_zone', 'family', 'baseline', 'metric', 'value', 'difference_is',
        'model_value', 'baseline_value', 'observations', 'locations']
    result = pd.DataFrame(rows, columns=columns)
    if not len(result):
        raise ValueError('No regional day-metric scores available')
    return result

def run(base=BASE):
    base = release_directory(base)
    destination = base / 'analysis'
    source = destination / 'day_en.csv'
    output = destination / 'day_en_contrasts.csv'
    table = contrasts(pd.read_csv(source))
    table.to_csv(output, index=False)
    summary = dict(complete=True, version=VERSION, rows=len(table),
        input_sha256={'day_en.csv': sha(source)},
        output_sha256={output.name: sha(output)}, implementation_sha256=sha(Path(__file__)),
        baselines=list(BASELINES), models=list(RICH_MODELS), metrics=list(METRICS),
        support='Identical common finite observations across all five families within each protocol and EN zone',
        difference_is='model_minus_baseline',
        mae_interpretation='Negative differences mean lower model MAE than the thermal baseline',
        bias_interpretation='Differences are signed shifts in bias; a negative difference is not necessarily an improvement',
        uncertainty='Point estimates only; no confidence intervals or regional significance claims')
    dump(destination / 'regional_summary.json', summary)
    return summary

def attach_to_analysis_summary(base=BASE, regional=None):
    """Attach completed regional postprocessing to an existing analysis receipt."""
    base = release_directory(base)
    regional = run(base) if regional is None else regional
    destination = base / 'analysis'
    path = destination / 'summary.json'
    summary = json.loads(path.read_text())
    if not summary.get('complete') or summary.get('version') != VERSION:
        raise ValueError('Regional postprocessing requires a complete current-release analysis summary')
    summary['regional_comparison'] = ('Within each EN and protocol, richer model minus T and nonlinear_T '
        'on identical six-family common-finite support')
    summary['outputs'].update(regional['output_sha256'])
    summary['outputs']['regional_summary.json'] = sha(destination / 'regional_summary.json')
    summary['regional_postprocessing_sha256'] = sha(Path(__file__))
    dump(path, summary)
    return summary

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=BASE)
    parser.add_argument('--attach-summary', action='store_true')
    args = parser.parse_args()
    result = run(args.output)
    if args.attach_summary:
        attach_to_analysis_summary(args.output, result)
