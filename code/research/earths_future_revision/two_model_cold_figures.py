"""Saved temperature replay of the two reported phenology models."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plotting import common
from .figures import axis, canvas
from .nature_reference_style import COLORS, INK, NAMES
from .two_model_cold_diagnostics import OUT
from .two_model_config import FAMILIES, PUBLICATION
from .nature_reference_style import MODEL_MARKERS, ROW_TINT

PROTOCOLS = ('spatial', 'temporal_2011')
METRICS = {'T': 'linear_duration_change_d', 'linear_MLP': 'residual_duration_change_d'}


def _replay_summary(tables):
    pulse = tables['temperature_pulse_summary']
    return pulse[pulse.phase.eq('milk_maturity') & pulse.group.eq('below15C') & pulse.warming_c.eq(2)
        & pulse.metric.isin(METRICS.values()) & pulse.protocol.isin(PROTOCOLS)]


def create_figure(tables):
    """Show the saved paired replay estimates and their pointwise intervals."""
    summary = _replay_summary(tables).set_index(['metric', 'protocol'])
    if not summary.index.is_unique:
        raise ValueError('Replay estimates must be unique by metric and validation split')
    height = 10.5
    with plt.rc_context(common.STYLE):
        fig = canvas(height)
        ax = axis(fig, (2.15, 2.20, 16.45, 6.60), height, None)
        ax.axvspan(-.5, .5, color=ROW_TINT, lw=0)
        ax.axhline(0, color=INK, lw=.8, zorder=1)
        key = []
        for index, family in enumerate(FAMILIES):
            rows = summary.loc[METRICS[family]].loc[list(PROTOCOLS)]
            value, low, high = rows[['value', 'low', 'high']].to_numpy(float).T
            x = np.arange(2) + (index - .5) * .48
            # A light interval line keeps the saved endpoints visible without
            # repeating a filled range glyph.
            for xx, lo, hi in zip(x, low, high):
                ax.plot([xx, xx], [lo, hi], color=COLORS[family], alpha=.9,
                    lw=1.15, solid_capstyle='round', zorder=3)
                ax.plot([xx-.06, xx+.06], [lo, lo], color=COLORS[family], lw=1.0, zorder=3)
                ax.plot([xx-.06, xx+.06], [hi, hi], color=COLORS[family], lw=1.0, zorder=3)
            handle, = ax.plot(x, value, linestyle='', marker=MODEL_MARKERS[family],
                color=COLORS[family], markerfacecolor=COLORS[family],
                markeredgecolor=COLORS[family], ms=6, zorder=4)
            key.append(handle)
            for xx, estimate, left, right in zip(x, value, low, high):
                label = f'{estimate:.2f}\n[{left:.2f}, {right:.2f}]'.replace('-', '−')
                ax.annotate(label, xy=(xx, left), xytext=(0, -7), textcoords='offset points',
                    ha='center', va='top', color=INK, linespacing=1.25)
        lower = min(0., summary.low.min())
        upper = max(2., summary.high.max() + 1)
        ax.set(xlim=(-.5, 1.5), xticks=range(2), xticklabels=['Spatial validation', 'Later-year validation'],
            xlabel='Milk to maturity under +2 °C warming', ylabel='Predicted duration change (d)',
            ylim=(np.floor((lower - .31*(upper-lower))/5)*5, upper))
        ax.spines[['top', 'right']].set_visible(False)
        ax.tick_params(axis='x', length=0, pad=5)
        ax.yaxis.labelpad = 9
        ax.xaxis.labelpad = 6
        fig.legend(key, [NAMES[f] for f in FAMILIES], loc='upper center',
            bbox_to_anchor=(.54, .98), ncol=2, frameon=False)
        return fig


def build(tables=None, stem='figs5'):
    from .two_model_content import _verified_path
    from .two_model_export import finish

    table_name = 'temperature_pulse_summary'
    source = OUT / (table_name + '.csv')
    if tables is None:
        tables = {table_name: pd.read_csv(_verified_path(OUT, source.name))}
    response = _replay_summary(tables)
    support_columns = ['sampled_sequences', 'represented_sequences', 'weather_cells']
    support = response[['protocol', 'phase', 'warming_c', 'group', *support_columns]].drop_duplicates()
    caption = (
        'Fig. S5. Fitted milk-to-maturity duration response to prescribed warming in cool conditions. '
        'The replay adds 2 °C to both daily Tmin and Tmax during the 30 d before recorded maturity for '
        'sequences with an unperturbed mean temperature below 15 °C over those days. Eligibility requires '
        'retained native dated milk and black-point maturity events and finite baseline durations from '
        'both fitted models. Points show inverse-selection-weighted changes in predicted duration from '
        'unperturbed to warmed weather. Negative values indicate shorter predicted durations. Thin interval lines '
        'and bracketed values show pointwise 95% intervals from 4,000 paired whole-weather-cell bootstrap draws. '
        'encode the ranges while the model symbols mark their estimates. The workbook '
        'gives sample support by split. Milk-to-maturity follows the primary flowering-proxy-to-milk '
        'exposure window. Section S6 describes the replay.'
    )
    return finish(PUBLICATION, stem, create_figure(tables),
        [('replay_response', response.drop(columns=support_columns)), ('replay_support', support)], caption,
        inputs=[Path(__file__), OUT / 'verification.json', source],
        extra=dict(panels=1, figure_title_in_image=False, panel_titles=False, families=list(FAMILIES),
            new_fits=False, new_resampling=False, stage_labels='Native dated milk and black-point maturity events',
            all_text_nonoverlapping=True))
