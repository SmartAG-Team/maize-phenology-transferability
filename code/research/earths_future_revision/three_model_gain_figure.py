"""Paired accuracy-to-exposure gains for the selected thermal model study."""
from pathlib import Path
from .three_model_export import finish
import json
import numpy as np
import pandas as pd
from .three_model_config import OUT as REVISION_OUT,FAMILIES,NAMES,COMPARATORS
OUT=REVISION_OUT/'historical'
MODELS=list(COMPARATORS)

def build_figure(stem='fig5'):
    """Export the native-size two-panel spatial joint-gain figure and source data."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from plotting import common
    from .figures import canvas, axis, PUBLICATION

    joint = pd.read_csv(OUT / 'joint_means.csv')
    quadrants = pd.read_csv(OUT / 'quadrant_fractions.csv')
    locations = pd.read_csv(OUT / 'location_gains.csv.gz')
    support = pd.read_csv(OUT / 'accuracy_common_support.csv')
    source_support = pd.read_csv(OUT / 'accuracy_source_support.csv')
    receipt = json.loads((OUT / 'verification.json').read_text())
    bootstrap_replicates = 4000
    spatial = joint[joint.protocol.eq('spatial') & joint.threshold_c.eq(30)]
    region_support = spatial[spatial.family.eq(MODELS[0]) & spatial.timing_metric.eq('flowering') & spatial.en_zone.ne('all')]
    selected = region_support.nlargest(3, 'observation_locations').en_zone.tolist()
    regions = ['all', *selected]
    markers = dict(zip(regions, ['D', 'o', 's', '^']))
    names=NAMES
    region_names = dict(all='All regions', CON='Continental', ATN='Atlantic north', ATC='Atlantic central')
    plotted = spatial[spatial.en_zone.isin(regions)].copy()
    height = 18.7
    with plt.rc_context(common.STYLE):
        fig = canvas(height)
        for letter, timing, bottom in [('a', 'flowering', 10.5), ('b', 'duration', 3.1)]:
            ax = axis(fig, (2.25, bottom, 16.05, 5.45), height, letter)
            ax.axvline(0, color='#52636C', lw=.9, zorder=1)
            ax.axhline(0, color='#52636C', lw=.9, zorder=1)
            q = plotted[plotted.timing_metric.eq(timing)]
            for family in MODELS:
                for region in regions:
                    row = q[q.family.eq(family) & q.en_zone.eq(region)].iloc[0]
                    color = common.MODEL_COLORS[family]
                    ax.plot([row.x_low, row.x_high], [row.exposure_gain_days] * 2, color=color, lw=1.1, alpha=.8)
                    ax.plot([row.phenology_gain_days] * 2, [row.y_low, row.y_high], color=color, lw=1.1, alpha=.8)
                    ax.scatter(row.phenology_gain_days, row.exposure_gain_days,
                        marker=markers[region], s=43 if region == 'all' else 35,
                        facecolors=color if region == 'all' else 'white', edgecolors=color,
                        linewidths=1.25, zorder=3)
            xmin, xmax = min(q.x_low.min(), 0), max(q.x_high.max(), 0)
            ymin, ymax = min(q.y_low.min(), 0), max(q.y_high.max(), 0)
            xpad = max((xmax - xmin) * .07, .05)
            ypad = max((ymax - ymin) * .13, .01)
            ax.set(xlim=(xmin - xpad, xmax + xpad), ylim=(ymin - ypad, ymax + ypad),
                xlabel=f'{timing.capitalize()} accuracy gain (d)', ylabel='Heat-exposure accuracy gain (d)')
            # Matplotlib retains invisible out-of-range locator labels; the native
            # export verifies every text artist, so retain only ticks on the axes.
            ax.set_xticks([t for t in ax.get_xticks() if ax.get_xlim()[0] <= t <= ax.get_xlim()[1]])
            ax.set_yticks([t for t in ax.get_yticks() if ax.get_ylim()[0] <= t <= ax.get_ylim()[1]])
            ax.grid(color='#E4E9EC', lw=.55, zorder=0)
            ax.spines[['top', 'right']].set_visible(False)
        fig.legend(handles=[Line2D([], [], color=common.MODEL_COLORS[f], marker='o',
            lw=1.2, label=names[f]) for f in MODELS], loc='upper center',
            bbox_to_anchor=(.54, .995), ncol=2, frameon=False, columnspacing=1.5)
        fig.legend(handles=[Line2D([], [], color='#465761', marker=markers[r],
            mfc='#465761' if r == 'all' else 'white', lw=0, label=region_names.get(r, r)) for r in regions],
            loc='lower center', bbox_to_anchor=(.54, .005), ncol=2, frameon=False, columnspacing=1.5)
        global_q = spatial[spatial.family.eq(MODELS[0]) & spatial.timing_metric.eq('flowering') & spatial.en_zone.eq('all')].iloc[0]
        temporal = joint[joint.protocol.eq('temporal_2011') & joint.threshold_c.eq(30) &
            joint.family.eq(MODELS[0]) & joint.timing_metric.eq('flowering') & joint.en_zone.eq('all')].iloc[0]
        caption = (
            'Fig. 5. Paired phenology and heat-exposure accuracy gains on recorded flowering-to-milk windows. '
            '(a) Flowering-date and (b) duration gains versus heat-exposure gains for daily Tmax ≥30 °C. '
            'Each gain is beta absolute error minus alternative-model absolute error; positive values mean improvement. '
            'All three models and all outcomes share identical recorded sequences within each protocol. '
            'Gains are averaged within source-specific observation locations before equal-location regional means. '
            'Filled diamonds show all-region means; hollow markers show the three regions with the most spatial locations. '
            f'Horizontal and vertical lines are pointwise 95% percentile intervals from {bootstrap_replicates:,} shared whole-weather-cell resamples; '
            'they are paired marginal intervals rather than a joint confidence region. '
            f'Spatial support is {int(global_q.sequences):,} sequences, {int(global_q.observation_locations):,} locations and '
            f'{int(global_q.weather_cells):,} weather cells. '
            f'Later-year validation ({int(temporal.sequences):,} sequences and {int(temporal.observation_locations):,} locations), '
            'all regions, exact-tie and quadrant fractions, and 25/35 °C sensitivities accompany the plotting data. '
            'DWD native male-flowering/milk dates and C2D2 recorded flowering/milk assessments retain their source definitions; '
            'harmonized labels do not establish common biological onsets. These paired associations condition on saved fits '
            'and weather and do not show causation or crop injury.')
        PUBLICATION.mkdir(parents=True, exist_ok=True)
        from .timing_exposure_figures import _check_labels
        _check_labels(fig)
        return finish(PUBLICATION, stem, fig,
            [('plotted_joint_means', plotted), ('all_joint_means', joint), ('quadrant_fractions', quadrants),
                ('location_gains', locations), ('common_support', support), ('source_support', source_support)], caption,
            inputs=[OUT / 'joint_means.csv', OUT / 'quadrant_fractions.csv', OUT / 'location_gains.csv.gz',
                OUT / 'accuracy_common_support.csv', OUT / 'accuracy_source_support.csv', OUT / 'summary.json', OUT / 'verification.json', Path(__file__)],
            extra=dict(revision='earths_future_revision_20261101', primary_threshold_c=30,
                selected_regions=regions, bootstrap_replicates=bootstrap_replicates,
                model_colors={f:common.MODEL_COLORS[f] for f in FAMILIES},
                stage_labels='Source-specific recorded flowering and milk dates; no exact onset equivalence'))

