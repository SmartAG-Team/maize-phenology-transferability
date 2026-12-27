"""Graphical summary with validation settings distinguished from metric names."""

from data_paths import release_directory

from data_paths import dataset_file

from pathlib import Path

import pandas as pd

import matplotlib.pyplot as plt

from .data import BASE

from .figures import common, new_figure, _diagram, finish

from .ssp_climate import OUT as SSP_OUT

from .site_accuracy import OUT as SITE_OUT

def build(base=BASE):
    from .published_models import configure
    configure()
    from .figures import finish
    base = release_directory(base)
    paths = {
        'pooled_scores': base/'analysis/day_overall.csv',
        'location_support': SITE_OUT/'support_sensitivity.csv',
        'ssp_responses': SSP_OUT/'ensemble_responses.csv',
    }
    from .validation_plots import published_frame
    tables = {name: published_frame(pd.read_csv(path)) for name, path in paths.items()}
    scores = tables['pooled_scores']
    def mae(family):
        q = scores[scores.protocol.eq('spatial') & scores.family.eq(family) & scores.metric.eq('mae_days')]
        assert len(q) == 1
        return float(q.value.iloc[0])
    support=tables['location_support'];support=support[support.source.eq('all')].set_index('minimum_observations')
    future=tables['ssp_responses']
    future=future[future.en_zone.eq('all')&future.scenario.eq('ssp585')&future.metric.eq('R6_date_change')].set_index('family')
    labels = [
        f'Spatial validation\nMAE (d)\nLinear {mae("T"):.2f} · Beta {mae("nonlinear_T"):.2f}\nMLP {mae("residual_MLP"):.2f}',
        f'Spatial transfer\nMLP lower MAE\n{100*support.loc[1,"improved_fraction"]:.1f}% of locations\n{100*support.loc[10,"improved_fraction"]:.1f}% with ≥10 records',
        f'SSP5-8.5, 2041–2060\nR6 advancement (d)\nLinear {abs(future.loc["T","value"]):.1f} · Beta {abs(future.loc["nonlinear_T","value"]):.1f}\nMLP {abs(future.loc["residual_MLP","value"]):.1f}',
    ]
    with plt.rc_context(common.STYLE):
        fig = new_figure(7.6)
        label, box, arrow, nodes, edges, verify = _diagram(fig, 19, 7.6)
        for name, x, text in zip(['data', 'models', 'test'], [.4, 6.75, 13.1], labels):
            box(name, x, 3.5, 5.5, 3.5, text)
        box('outputs', .4, .4, 18.2, 2.2,
            'Historical skill and climate responses inform phenology model choice\n'
            'Observation constraints · developmental duration · climate forcing\n'
            'European validation and SSP climate projections')
        arrow('data', 'models', 5.9, 5.25, 6.75, 5.25)
        arrow('models', 'test', 12.25, 5.25, 13.1, 5.25)
        arrow('models', 'outputs', 9.5, 3.5, 9.5, 2.6)
        verify()
        return finish(base, 'graphical_abstract', fig,
            [('nodes', pd.DataFrame(nodes)), ('edges', pd.DataFrame(edges)), *tables.items()],
            'Graphical abstract. Historical performance, variation among observation locations and projected maturity changes. '
            'Overall MAE uses the five-model spatial-validation cohort. '
            'Location fractions compare MLP with beta thermal over all 4,530 source-specific observation locations and the subset of 2,596 locations '
            'with at least ten observations. R6 advancement compares SSP5-8.5 in 2041–2060 with 1995–2014, '
            'averaging five climate models at identical complete locations under fixed sowing and historical reference-climate inputs. '
            'Advancement is the negative of future-minus-historical date change. All values are in days; '
            'historical errors and scenario responses are distinct quantities.',
            [Path(__file__), (dataset_file(base, 'manifest.json')), *paths.values()])

if __name__ == '__main__': build()
