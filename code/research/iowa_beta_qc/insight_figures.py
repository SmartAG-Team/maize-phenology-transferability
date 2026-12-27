"""Source comparisons and timing-error decompositions at native journal size."""

from data_paths import release_directory

from pathlib import Path

import matplotlib.pyplot as plt

from matplotlib.lines import Line2D

from matplotlib.patches import Patch

from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

import numpy as np

import pandas as pd

from .data import BASE

PROTOCOLS = ['spatial', 'temporal_2011']

LABELS = ['Spatial', 'Temporal']

PROTOCOL_COLORS = ['#0072B2', '#D55E00', '#009E73']

PROTOCOL_MARKERS = ['o', 's', '^']

BLUE, GOLD, INK = '#0072B2', '#D55E00', '#34454F'

def signed(value):
    return f'{value:+.2f}'.replace('-', '−')

def row(frame, **conditions):
    for key, value in conditions.items(): frame = frame[frame[key].eq(value)]
    if len(frame) != 1: raise ValueError((conditions, len(frame)))
    return frame.iloc[0]

def panel(fig, f, height, box, letter):
    ax = f.axis(fig, *box, height, None)
    ax._publication_panel = f'({letter})'
    fig.text(.45 / 19, (box[1] + box[3] + .18) / height,
             ax._publication_panel, ha='left', va='bottom', fontsize=12)
    return ax

def clean(ax, *, grid='y'):
    for spine in ['top', 'right']: ax.spines[spine].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis=grid, color='#E2E7EA', lw=.6)

def interval(ax, x, estimate, color, marker='o', *, size=6):
    ax.errorbar(x, estimate.value,
                yerr=np.array([[estimate.value-estimate.low], [estimate.high-estimate.value]]),
                fmt=marker, ms=size, color=color, elinewidth=1.4, capsize=3,
                markeredgewidth=1.1, zorder=5)

def assessment(base=BASE):
    from . import figures as f
    base = release_directory(base); path = base/'analysis'; height = 17.8
    source = pd.read_csv(path/'precision_mlp_minus_beta.csv')
    source = source[source.metric.eq('mae_days') & source.protocol.isin(PROTOCOLS)]
    interval_scores = pd.read_csv(path/'insight_interval_scores.csv')
    q = interval_scores[interval_scores.family.eq('residual_MLP')
                        & interval_scores.dimension.eq('overall')
                        & interval_scores.protocol.isin(PROTOCOLS)]
    with plt.rc_context(f.common.STYLE):
        fig = f.new_figure(height)
        ax = panel(fig, f, height, (2.5, 10.4, 14.8, 5.2), 'a')
        ax.set(xlim=(-.35, 1.35), ylim=(-.66, .36), xticks=[0, 1],
               xticklabels=['Stage-arrival\ndates', 'Growth stage\nassessments'],
               yticks=[-.6, -.3, 0, .3], ylabel='MLP − beta ΔMAE (d)')
        clean(ax); ax.axhline(0, color='#7D8990', lw=.9)
        plotted_sources = []
        for protocol, color, marker in zip(PROTOCOLS, PROTOCOL_COLORS, PROTOCOL_MARKERS):
            a, b = [row(source, protocol=protocol, source=s) for s in ['DWD', 'C2D2']]
            ax.plot([0, 1], [a.value, b.value], color=color, lw=1.7, alpha=.8, zorder=3)
            for x, estimate in [(0, a), (1, b)]:
                interval(ax, x, estimate, color, marker)
                ax.annotate(signed(estimate.value), (x, estimate.value),
                            xytext=(-12 if x == 0 else 12, 0), textcoords='offset points',
                            ha='right' if x == 0 else 'left', va='center', color=color, fontsize=12,
                            bbox=dict(facecolor='white', edgecolor='none', pad=.15))
                plotted_sources.append(dict(estimate, panel='(a)', x=x, y=estimate.value,
                                            color=color, marker=marker))
        handles = [Line2D([], [], color=c, marker=m, lw=1.6, label=n)
                   for c, m, n in zip(PROTOCOL_COLORS, PROTOCOL_MARKERS, LABELS)]
        fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.54, .985),
                   ncol=2, frameon=False, columnspacing=1.3, handletextpad=.5)

        ax = panel(fig, f, height, (2.5, 1.4, 14.8, 6.2), 'b')
        ax.set(xlim=(-.65, len(PROTOCOLS)-.35), ylim=(-.73, .49), xticks=range(len(PROTOCOLS)), xticklabels=LABELS,
               yticks=[-.6, -.3, 0, .3], ylabel='Contribution to ΔMAE (d)')
        clean(ax); ax.axhline(0, color='#7D8990', lw=.9)
        contributions = []
        for k, protocol in enumerate(PROTOCOLS):
            centre, width, total = [row(q, protocol=protocol, metric=m)
                                    for m in ['center_mae', 'width_mae', 'mae_change']]
            assert np.isclose(centre.value + width.value, total.value, atol=1e-12)
            for offset, estimate, color, component in [(-.23, centre, BLUE, 'Interval centre'),
                                                       (.23, width, GOLD, 'Interval width')]:
                x = k + offset
                ax.bar(x, estimate.value, width=.29, color=color, alpha=.68,
                       edgecolor=color, linewidth=.8, zorder=3)
                interval(ax, x, estimate, color, marker='none')
                label_y = estimate.high + .035 if estimate.value >= 0 else estimate.low - .035
                ax.text(x, label_y, signed(estimate.value), ha='center',
                        va='bottom' if estimate.value >= 0 else 'top', fontsize=12, color=color)
                contributions.append(dict(estimate, panel='(b)', component=component,
                                          x=x, y=estimate.value, color=color))
            # The total interval is obtained from paired changes, not added component limits.
            ax.plot([k, k], [0, total.value], color=INK, lw=.9, ls=':', zorder=2)
            interval(ax, k, total, INK, marker='D', size=5)
            contributions.append(dict(total, panel='(b)', component='Total',
                                      x=k, y=total.value, color=INK))
        ax.legend(handles=[Patch(facecolor=BLUE, alpha=.68, label='Interval centre'),
                           Patch(facecolor=GOLD, alpha=.68, label='Interval width'),
                           Line2D([], [], color=INK, marker='D', lw=0, label='Total')],
                  loc='lower center', bbox_to_anchor=(.5, 1.07), ncol=3, frameon=False,
                  columnspacing=1.0, handletextpad=.5)
        caption = (
            'Fig. 13. Observation-specific errors and stage-interval decomposition. '
            '(a) Connected estimates compare MLP-minus-beta MAE differences between stage-arrival dates '
            'and growth stage assessments under spatial and 2011 temporal validation; the two observation types contain different records. '
            '(b) Diverging bars show symmetric contributions of interval centre and width to the MAE difference '
            'for nonterminal growth stage assessments. Diamonds show their sum. All whiskers are pointwise 95% '
            'weather-grid-cell bootstrap confidence intervals; total intervals are calculated from paired total changes. '
            'Negative values indicate lower MAE. Panel (b) excludes R6 and missing upper boundaries and therefore '
            'uses a different assessment subset from panel (a). Contributions describe interval compatibility, '
            'not accuracy of unobserved arrival dates. Component estimates have dependent uncertainty.')
        return f.finish(base, 'fig13', fig,
            [('source_contrasts', pd.DataFrame(plotted_sources)),
             ('interval_contributions', pd.DataFrame(contributions)), ('interval_total_and_bias', q)],
            caption, [path/'precision_mlp_minus_beta.csv', path/'insight_interval_scores.csv', Path(__file__)],
            plot_types=['connected_source_comparisons', 'diverging_contribution_bars'],
            displayed_uncertainty='Source, component and paired-total pointwise 95% bootstrap intervals')

def windows(base=BASE):
    from . import figures as f
    base = release_directory(base); path = base/'analysis'; height = 17.0
    paired = pd.read_csv(path/'insight_exposure_paired.csv')
    paired = paired[paired.threshold_c.eq(30) & paired.protocol.isin(PROTOCOLS)]
    scores = pd.read_csv(path/'insight_window_scores.csv')
    scores = scores[scores.protocol.isin(PROTOCOLS)].copy()
    q = scores[scores.family.eq('residual_MLP') & scores.protocol.isin(PROTOCOLS)]
    with plt.rc_context(f.common.STYLE):
        fig = f.new_figure(height)
        ax = panel(fig, f, height, (4.4, 8.1, 10.3, 7.7), 'a')
        ax.set(xlim=(-.72, .15), ylim=(-.25, .4), xticks=[-.6, -.4, -.2, 0],
               yticks=[-.2, 0, .2, .4], xlabel='Window-position ΔMAE (d)',
               ylabel='Window-duration ΔMAE (d)')
        ax.set_aspect('equal', adjustable='box')
        ax.axhspan(0, .4, xmin=0, xmax=.72/.87, color='#FFF7ED', zorder=0)
        ax.axhspan(-.25, 0, xmin=0, xmax=.72/.87, color='#EDF5F8', zorder=0)
        clean(ax, grid='both')
        ax.axhline(0, color='#7D8990', lw=1); ax.axvline(0, color='#7D8990', lw=1)
        changes = []
        label_y = [.15, -.21, .35]
        for protocol, name, color, marker, y_text in zip(PROTOCOLS, LABELS, PROTOCOL_COLORS,
                                                        PROTOCOL_MARKERS, label_y):
            position, duration = [row(paired, protocol=protocol, metric=m)
                                  for m in ['shift_mae', 'duration_mae']]
            ax.errorbar(position.value, duration.value,
                xerr=np.array([[position.value-position.low], [position.high-position.value]]),
                yerr=np.array([[duration.value-duration.low], [duration.high-duration.value]]),
                color=color, fmt=marker, ms=7, elinewidth=1.5, capsize=3, zorder=4)
            ax.text(position.value, y_text, name, color=color, ha='center', va='center', fontsize=12,
                    bbox=dict(facecolor='#FFF7ED' if y_text > 0 else '#EDF5F8',
                              edgecolor='none', pad=.15))
            changes.extend([dict(position, panel='(a)', dimension='Window position', x=position.value,
                                 y=duration.value, color=color, marker=marker),
                            dict(duration, panel='(a)', dimension='Window duration', x=position.value,
                                 y=duration.value, color=color, marker=marker)])

        ax = panel(fig, f, height, (3.4, 1.45, 15.0, 4.6), 'b')
        metrics = ['position_contribution', 'duration_contribution', 'mae_change']
        labels = ['Position', 'Duration', 'Total']
        values = np.empty((len(PROTOCOLS), 3)); contributions = []
        for i, protocol in enumerate(PROTOCOLS):
            for j, metric in enumerate(metrics):
                estimate = row(q, protocol=protocol, metric=metric)
                values[i, j] = estimate.value
                contributions.append(dict(estimate, panel='(b)', component=labels[j], row=i, column=j))
            assert np.isclose(values[i, 0]+values[i, 1], values[i, 2], atol=1e-12)
        cmap = LinearSegmentedColormap.from_list('error_contribution', [BLUE, 'white', GOLD])
        norm = TwoSlopeNorm(vmin=-.6, vcenter=0, vmax=.6)
        ax.imshow(values, cmap=cmap, norm=norm, aspect='auto', interpolation='nearest')
        ax.set(xticks=range(3), xticklabels=labels, yticks=range(len(PROTOCOLS)), yticklabels=LABELS)
        ax.xaxis.tick_top(); ax.tick_params(axis='both', length=0, pad=8)
        for spine in ax.spines.values(): spine.set_visible(False)
        for edge in [.5, 1.5]:
            ax.axvline(edge, color='white', lw=3)
        for edge in np.arange(.5,len(PROTOCOLS)-.5,1):
            ax.axhline(edge, color='white', lw=3)
        for record in contributions:
            color = 'white' if abs(record['value']) > .38 else INK
            text = signed(record['value']) + '\n[' + signed(record['low']) + ', ' + signed(record['high']) + ']'
            ax.text(record['column'], record['row'], text, ha='center', va='center',
                    fontsize=12, linespacing=1.35, color=color)
        fig.text(.57, .35/height, 'Contribution to boundary ΔMAE (d); [95% CI]',
                 ha='center', va='center', fontsize=12)
        caption = (
            'Fig. 14. Development-window position and duration errors. '
            '(a) MLP-minus-beta changes in MAE for window position and duration. Blue and orange quadrants indicate '
            'improvement in both quantities and improved position with poorer duration, respectively. Whiskers show marginal '
            '95% weather-grid-cell bootstrap confidence intervals. Position error is the mean of signed start and end '
            'errors; duration error is their difference. (b) Symmetric position and duration contributions to the change '
            'in mean absolute boundary error and their paired total. Cells show estimates and pointwise 95% confidence '
            'intervals; blue indicates negative and orange positive values on a symmetric scale. Unrounded contributions sum exactly '
            'and have dependent uncertainty. All values are in days, using identical dated flowering-to-milk sequences '
            'within spatial and 2011 temporal validation.')
        return f.finish(base, 'fig14', fig,
            [('position_duration_mae', pd.DataFrame(changes)),
             ('boundary_contributions', pd.DataFrame(contributions)), ('all_window_scores', scores)],
            caption, [path/'insight_exposure_paired.csv', path/'insight_window_scores.csv', Path(__file__)],
            plot_types=['position_duration_tradeoff', 'annotated_contribution_matrix'],
            matrix_colour_scale=dict(minimum=-.6, centre=0, maximum=.6, unit='d'),
            displayed_uncertainty='Marginal position/duration and component/paired-total pointwise 95% bootstrap intervals')

def build(base=BASE):
    return [assessment(base), windows(base)]

if __name__ == '__main__':
    print(build())
