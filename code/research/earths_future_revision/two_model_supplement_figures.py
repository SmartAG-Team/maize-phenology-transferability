"""Five focused supplements from the saved linear/residual ML evidence.

Plotting never refits models or generates inference. Saved point estimates,
intervals and exact two-model cohorts remain the source of every panel.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.mlab import GaussianKDE
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

from plotting import common
from .figures import axis, canvas
from .two_model_config import CLIMATE, FAMILIES, HIST, PUBLICATION, ZONES
from .nature_reference_style import COLORS, NAMES, DIFFERENCE, INK, MODEL_MARKERS, ROW_TINT, DATE, DURATION

PROTOCOLS = [('spatial', 'Spatial', 's'), ('temporal_2011', 'Later years', 'D')]
# Keep validation designs visually distinct from the blue and orange models.
PROTOCOL_COLORS = {'spatial': '#364C5C', 'temporal_2011': '#83546D'}
RULE = '#9BAAB4'
THRESHOLDS = [25, 30, 35]


def _clean(ax, grid='y'):
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(False)
    if grid == 'x':
        ax.spines['left'].set_visible(False)


def _stripe_rows(ax, n, *, xmax=1):
    for row in range(0, n, 2):
        ax.axhspan(row-.5, row+.5, xmax=xmax, facecolor=ROW_TINT, lw=0,
            zorder=0, clip_on=False)


def _protocol_key(protocol, label, marker):
    color = PROTOCOL_COLORS[protocol]
    return Line2D([], [], marker=marker, ls='', color=color, label=label,
        mfc='white' if protocol == 'temporal_2011' else color)


def _unique(frame, columns):
    if frame.duplicated(columns).any():
        raise ValueError(f'Displayed estimates must be unique on {columns}')


def _interval_points(ax, rows, position, *, horizontal=False, color=INK, marker='o', hollow=False):
    q = rows
    error = np.vstack([q.value-q.low, q.high-q.value])
    if not np.isfinite(q[['value', 'low', 'high']].to_numpy()).all() or (error < -1e-12).any():
        raise ValueError('Finite pointwise intervals containing their saved estimate required')
    positions = np.asarray(position, dtype=float)
    values = q.value.to_numpy(float)
    lows = q.low.to_numpy(float)
    highs = q.high.to_numpy(float)
    # Use a light interval line instead of a filled range glyph. Endpoint dots
    # carry the interval while the centre marker carries the estimate.
    for p, low, high in zip(positions, lows, highs):
        if horizontal:
            ax.plot([low, high], [p, p], color=color, alpha=.86, lw=1.15,
                solid_capstyle='round', zorder=3)
            ax.plot([low, high], [p, p], linestyle='', marker='o',
                markersize=3.2, markerfacecolor='white', markeredgecolor=color,
                markeredgewidth=.8, color=color, zorder=4)
        else:
            ax.plot([p, p], [low, high], color=color, alpha=.86, lw=1.15,
                solid_capstyle='round', zorder=3)
            ax.plot([p, p], [low, high], linestyle='', marker='o',
                markersize=3.2, markerfacecolor='white', markeredgecolor=color,
                markeredgewidth=.8, color=color, zorder=4)
    if horizontal:
        ax.plot(values, positions, linestyle='', marker=marker, color=color,
            markerfacecolor='white' if hollow else color, markeredgecolor=color,
            markersize=4.8, zorder=4)
    else:
        ax.plot(positions, values, linestyle='', marker=marker, color=color,
            markerfacecolor='white' if hollow else color, markeredgecolor=color,
            markersize=4.8, zorder=4)


def _source_paths(keys=(), climate_keys=()):
    paths = [Path(__file__)]
    for folder, names in [(HIST, keys), (CLIMATE, climate_keys)]:
        for name in names:
            options = [folder/(name+'.csv'), folder/(name+'.csv.gz')]
            p = next((p for p in options if p.exists()), None)
            if p is None:
                raise FileNotFoundError(f'Missing stable source table: {folder/name}')
            paths.append(p)
        if names:
            paths.append(folder/'summary.json')
    return paths


def _finish(stem, fig, tables, caption, *, keys=(), climate_keys=(), **extra):
    from .two_model_export import finish
    for name, frame in tables:
        if 'family' in frame and not set(frame.family.dropna()).issubset(FAMILIES):
            raise ValueError(f'Unselected model in {name}')
    return finish(PUBLICATION, stem, fig, tables, caption,
        inputs=_source_paths(keys, climate_keys), extra=dict(
            all_text_nonoverlapping=True,
            families=list(FAMILIES), new_fits=False, new_resampling=False,
            stage_labels='Recorded flowering-proxy and milk endpoints',
            visual_revision='Two-model supplement, 2026-12-17', **extra))


def location_errors(tables):
    """Select location distributions and verify the saved equal-location means."""
    local = tables['location_errors']
    local = local[local.threshold_c.eq(30) & local.outcome.isin(['flowering', 'milk', 'duration'])].copy()
    scores = tables['exposure_scores']
    scores = scores[scores.threshold_c.eq(30) & scores.metric.eq('mae_days') &
        scores.outcome.isin(['flowering', 'milk', 'duration'])].copy()
    if set(scores.family) != set(FAMILIES):
        raise ValueError('Exactly the selected two models are required')
    _unique(local, ['protocol', 'outcome', 'location_id'])
    _unique(scores, ['protocol', 'outcome', 'family'])
    for row in scores.itertuples():
        col = 'linear_mae' if row.family == 'T' else 'mlp_mae'
        q = local[local.protocol.eq(row.protocol) & local.outcome.eq(row.outcome)]
        if not len(q) or not np.isclose(q[col].mean(), row.value, rtol=0, atol=1e-10):
            raise ValueError('Saved MAE must equal the observation-location distribution mean')
    return local, scores


def attribution_tables(tables):
    """Preserve signed fixed-weather accounting and matched eligibility."""
    summary = tables['attribution_summary']
    selected = summary[summary.threshold_c.eq(30)].copy()
    support = tables['attribution_support']
    support = support[support.threshold_c.eq(30)].copy()
    _unique(selected, ['protocol', 'en_zone', 'metric'])
    _unique(support, ['protocol', 'en_zone'])
    wide = selected.pivot(index=['protocol', 'en_zone'], columns='metric', values='value')
    for p, z in wide.index:
        q = wide.loc[(p, z)]
        if not (np.isclose(q.timing+q.duration, q.total, atol=1e-10, rtol=0) and
                np.isclose(q.duration-q.timing, q.duration_minus_timing, atol=1e-10, rtol=0)):
            raise ValueError('Saved signed date/duration contributions must reconcile exactly')
    merged = selected.merge(support, on=['protocol', 'threshold_c', 'en_zone'],
        how='left', validate='many_to_one')
    if not (merged.locations.eq(merged.eligible_locations).all() and
            merged.sequences.eq(merged.eligible_sequences).all()):
        raise ValueError('Attribution estimates and eligibility must use identical support')
    return selected, support


def robustness_rows(tables):
    """Retain combined-cohort weighting estimands and spatial-block intervals."""
    source = tables['evaluation_weight_gains']
    if not source.source.eq('all').all():
        raise ValueError('Robustness estimates must use the combined observation cohort')
    source = source[source.threshold_c.eq(30) & source.metric.eq('gain_days')].copy()
    block = tables['block_gains']
    block = block[block.threshold_c.eq(30) & block.metric.eq('gain_days')].copy()
    chunks = []
    choices = [('equal_location', 'all', 'Equal location'), ('equal_record', 'all', 'Equal window'),
        ('equal_zone', 'all', 'Equal region')]
    for i, (policy, native, label) in enumerate(choices):
        q = source[source.policy.eq(policy) & source.source.eq(native)].copy()
        if set(q.protocol) != {p for p, _, _ in PROTOCOLS}:
            raise ValueError(f'Missing selected robustness estimate: {policy}/{native}')
        chunks.append(q.assign(display_order=i, display_label=label, component='evaluation_weight'))
    for j, (km, origin) in enumerate([(50, 0.), (50, .5), (100, 0.), (100, .5)]):
        q = block[block.block_km.eq(km) & block.origin_fraction.eq(origin)].copy()
        if set(q.protocol) != {p for p, _, _ in PROTOCOLS}:
            raise ValueError(f'Missing spatial-block sensitivity: {km}/{origin}')
        chunks.append(q.assign(display_order=len(choices)+j,
            display_label=f'{km} km' + (', shifted' if origin else ', origin'), component='spatial_block'))
    shown = pd.concat(chunks, ignore_index=True)
    _unique(shown, ['protocol', 'display_order'])
    return shown


def build_robustness(tables, stem='figs1'):
    shown = robustness_rows(tables)
    height = 15.5
    with plt.rc_context(common.STYLE):
        fig = canvas(height)
        ax = axis(fig, (4.25, 1.65, 9.2, 10.95), height, None)
        _stripe_rows(ax, 7, xmax=1.56)
        for i, (protocol, label, marker) in enumerate(PROTOCOLS):
            q = shown[shown.protocol.eq(protocol)].sort_values('display_order')
            counts = q[['locations', 'sequences']].drop_duplicates()
            if len(counts) != 1:
                raise ValueError('A shared validation count requires common support across all rows')
            locations, windows = counts.iloc[0]
            center = .25+.5*i
            fig.legend(handles=[_protocol_key(protocol, label, marker)], loc='center',
                bbox_to_anchor=(center, 14.9/height), frameon=False, handletextpad=.3)
            fig.text(center, 14.18/height, f'{locations:,} locations · {windows:,} windows',
                ha='center', va='center', color=INK)
            ypos = 6-q.display_order.to_numpy() + (.19 if i == 0 else -.19)
            _interval_points(ax, q, ypos, horizontal=True, color=PROTOCOL_COLORS[protocol],
                marker=marker, hollow=i == 1)
            for y, row in zip(ypos, q.itertuples()):
                ax.text(1.29, y, f'{row.value:.2f}  [{row.low:.2f}, {row.high:.2f}]',
                    transform=ax.get_yaxis_transform(), ha='center', va='center', color=PROTOCOL_COLORS[protocol])
        labelrows = shown[shown.protocol.eq('spatial')].sort_values('display_order')
        lo, hi = float(shown.low.min()), float(shown.high.max())
        span = max(.1, hi-lo)
        ax.set(xlim=(min(0, lo)-span*.03, hi+span*.08), ylim=(-.5, 6.5),
            yticks=6-labelrows.display_order, yticklabels=labelrows.display_label,
            xlabel='Exposure MAE reduction (d)')
        ax.axvline(0, color=INK, lw=.85)
        ax.axhline(3.5, xmax=1.56, clip_on=False, color=RULE, lw=.7)
        ax.tick_params(axis='y', length=0, pad=8)
        _clean(ax, 'x')
        for x, title in [(2.2, 'Sensitivity'), (8.85, 'Daily Tmax ≥30 °C'), (16.12, 'Days [95% interval]')]:
            fig.text(x/19, 13.05/height, title, ha='center', va='center', weight='bold', color=INK)
        caption = ('Fig. S1. Robustness of the paired reduction in recorded-window heat-exposure MAE. '
            'Positive values mean lower error for residual ML than linear thermal. Symbols mark estimates and '
            'interval ranges show the pointwise 95% ranges '
            'show saved estimates and pointwise 95% intervals for spatial and later-year validation at '
            'daily Tmax ≥30 °C. The first three rows vary the evaluation weights on the combined cohort. '
            'The last four retain equal-location weighting and resample neighboring weather cells in 50 or '
            '100 km blocks. Origin denotes the projected-coordinate grid origin. Shifted denotes a half-block '
            'shift in both axes. Equal-region summaries assign equal total weight to represented regions. '
            'Location and window counts above the plot apply to all rows within each validation design. '
            'The workbook gives weather-cell and resampling-block counts and all evaluation weights. '
            'Intervals condition on frozen fits and quantify sampling variation under each '
            'declared weighting/resampling choice. Exposure counts hot-day overlap within recorded '
            'flowering-proxy-to-milk windows. These sensitivity comparisons are descriptive and are not '
            'an additional family of significance claims.')
        return _finish(stem, fig, [('displayed_robustness', shown),
            ('all_evaluation_weight_estimates', tables['evaluation_weight_gains']),
            ('all_block_estimates', tables['block_gains']), ('window_support', tables['window_support'])],
            caption, keys=('evaluation_weight_gains', 'block_gains', 'window_support'), panels=1,
            figure_title_in_image=False,panel_titles=False,
            uncertainty='Pointwise95% paired bootstrap; each row retains its declared evaluation estimand')


def build_windows(tables, stem='figs2'):
    local, scores = location_errors(tables)
    height = 19.8
    density_traces, point_traces = [], []
    # Use one transformation and extent for all endpoints and both designs.
    # Include every tail even if future plotting data extend beyond 300 d.
    upper = max(300., float(np.ceil(local[['linear_mae', 'mlp_mae']].max().max()/100)*100))
    ticks = np.array([0, 1, 3, 10, 30, 100, 300])
    with plt.rc_context(common.STYLE):
        fig = canvas(height)
        for row_index, (outcome, title, bottom) in enumerate([
            ('flowering', 'Flowering-proxy date', 13.55),
            ('milk', 'Milk date', 8.05), ('duration', 'Window duration', 2.55)]):
            for column_index, (protocol, _, _) in enumerate(PROTOCOLS):
                panel = 'abcdef'[2*row_index+column_index]
                ax = axis(fig, (3.75+7.95*column_index, bottom, 6.65, 3.75), height, panel)
                ax.texts[0].set_x(-.11)
                group = local[local.protocol.eq(protocol) & local.outcome.eq(outcome)]
                for j, family in enumerate(FAMILIES):
                    column = 'linear_mae' if family == 'T' else 'mlp_mae'
                    values = group[column].to_numpy()
                    if not len(values) or not np.isfinite(values).all() or (values < 0).any():
                        raise ValueError('Finite location-level absolute errors required')
                    transformed = np.log1p(values)
                    baseline = 1-j
                    # Density height is normalized independently; all tails and
                    # every location point remain in the native error cohort.
                    grid = np.linspace(transformed.min(), transformed.max(), 240)
                    kde = GaussianKDE(transformed, bw_method='scott')
                    density = kde.evaluate(grid)
                    scaled = .52*density/density.max()
                    ax.fill_between(grid, baseline, baseline+scaled,
                        facecolor=COLORS[family], alpha=.64, linewidth=0, zorder=2)
                    ax.plot(grid, baseline+scaled, color=INK, lw=.9, zorder=3)
                    ax.plot([grid[0],grid[-1]], [baseline,baseline], color=INK, lw=.6, zorder=2)
                    jitter = (np.arange(len(values))*.618033988749895) % 1
                    point_y = baseline-.08-.12*jitter
                    ax.scatter(transformed, point_y, s=3.0, c=COLORS[family],
                        alpha=.2, linewidth=0, rasterized=True, zorder=2)
                    row = scores[scores.protocol.eq(protocol) & scores.outcome.eq(outcome) &
                        scores.family.eq(family)].iloc[0]
                    mean, low, high = np.log1p([row.value, row.low, row.high])
                    _interval_points(ax,
                        pd.DataFrame({'value':[mean], 'low':[low], 'high':[high]}),
                        [baseline-.33], horizontal=True, color=INK,
                        marker=MODEL_MARKERS[family], hollow=True)
                    ax.text(.985, baseline+.30, f'{row.value:.2f} d', ha='right', va='center',
                        color=INK, transform=ax.get_yaxis_transform())
                    density_traces.append(pd.DataFrame(dict(protocol=protocol, outcome=outcome,
                        family=family, log1p_error=grid, absolute_error_days=np.expm1(grid),
                        kernel_density=density, scaled_density_height=scaled,
                        plotted_y=baseline+scaled, baseline_y=baseline,
                        bandwidth_log1p_days=float(kde.factor*np.std(transformed,ddof=1)))))
                    points = group[['location_id','source','weather_cell','en_zone','nseq']].copy()
                    point_traces.append(points.assign(protocol=protocol,outcome=outcome,family=family,
                        absolute_error_days=values,plotted_x_log1p_days=transformed,plotted_y=point_y))
                ax.set(xlim=(0,np.log1p(upper)), ylim=(-.55,1.60),
                    xticks=np.log1p(ticks), xticklabels=[str(v) for v in ticks],
                    yticks=[1,0], yticklabels=[NAMES[f] for f in FAMILIES] if column_index == 0 else [],
                    xlabel='Absolute error (d)' if row_index == 2 else '')
                ax.tick_params(axis='y', length=0, pad=8)
                ax.set_title(title, fontsize=12, pad=14)
                _clean(ax)
        support = tables['window_support'].query('threshold_c == 30')
        for i, (protocol, _, _) in enumerate(PROTOCOLS):
            x = (7.075+7.95*i)/19
            label = ['Spatial validation', 'Later-year validation'][i]
            row = support[support.protocol.eq(protocol)].iloc[0]
            fig.text(x, 19.1/height, label, ha='center', color=INK, weight='bold')
        cohorts = ' and '.join(f'{int(r.common_sequences):,} windows at {int(r.locations):,} locations '
            f'in {label.lower()} validation' for p, label in [('spatial', 'Spatial'), ('temporal_2011', 'Later-year')]
            for r in support[support.protocol.eq(p)].itertuples())
        caption = ('Fig. S2. Absolute differences from recorded window endpoints and durations across observation locations. '
            '(a, b) Flowering-proxy date, (c, d) milk date and (e, f) flowering-proxy-to-milk duration. '
            'Spatial validation is in the left column and later-year validation in the right. '
            'Horizontal ridges show kernel-smoothed distributions of observation-location mean absolute '
            'sequence errors on the pooled recorded-window validation cohort. Reference endpoints are retained '
            'dated-event dates or stage-assessment visit dates, which indicate stage occupancy. Light points '
            'show every observation location. Vertical jitter is deterministic and has no quantitative '
            'meaning. Ridges are normalized separately to the same peak height and do not encode sample size. '
            'Tails extend to the observed extrema without trimming. Black symbols and interval ranges show the '
            'equal-location MAEs and pointwise 95% whole-weather-cell bootstrap intervals, conditional '
            'on frozen fits. Numbers at right give the corresponding MAEs in days. '
            f'The cohort includes {cohorts}. '
            'All horizontal axes and densities use the same log(1 + error) scale, with ticks labelled in days. '
            'The native flowering proxies describe the stages defined in Methods. The two validation designs '
            'sample different populations.')
        return _finish(stem, fig, [('saved_mean_and_pointwise_CI', scores), ('location_absolute_errors', local),
            ('ridge_density_traces', pd.concat(density_traces,ignore_index=True)),
            ('all_location_point_traces', pd.concat(point_traces,ignore_index=True)),
            ('window_support', support)], caption, keys=('location_errors', 'exposure_scores', 'window_support'),
            panels=6, distribution='Horizontal location-error ridges and all location points; exact original recorded-window cohort')


def build_attribution(tables, stem='figs3'):
    shown, support = attribution_tables(tables)
    zones = ['all', *ZONES]
    height = 19.8
    valuecols = ['timing', 'duration', 'total']
    lo = float(shown[shown.metric.isin(valuecols)].value.abs().max())
    norm = TwoSlopeNorm(vmin=-max(lo, .1), vcenter=0, vmax=max(lo, .1))
    # Show one count when all scored locations are retained, and both
    # denominators if eligibility ever differs.
    common_support = support.eligible_locations.eq(support.scored_locations).all()
    with plt.rc_context(common.STYLE):
        fig = canvas(height)
        ax = axis(fig, (1.5, 10.60, 17., 6.35), height, 'a')
        ax.texts[0].set_x(-.075)
        # A wide support column preserves eligible Ns alongside every signed row.
        widths = [1.9, 2.15, 1.9, 2.55] if common_support else [1.6, 1.9, 1.6, 3.4]
        edges = np.cumsum([0, *widths, *widths])
        centers = (edges[:-1]+edges[1:])/2
        for pi, (protocol, _, _) in enumerate(PROTOCOLS):
            for zi, zone in enumerate(zones):
                q = shown[shown.protocol.eq(protocol) & shown.en_zone.eq(zone)].set_index('metric')
                s = support[support.protocol.eq(protocol) & support.en_zone.eq(zone)]
                for mi, metric in enumerate(valuecols):
                    ci = pi*4+mi
                    value = float(q.loc[metric, 'value']) if metric in q.index else np.nan
                    color = DIFFERENCE(norm(value)) if np.isfinite(value) else '#EFF2F4'
                    ax.add_patch(Rectangle((edges[ci], zi-.5), edges[ci+1]-edges[ci], 1,
                        facecolor=color, edgecolor='white', lw=.75))
                    number = '—' if not np.isfinite(value) else (
                        '0.00' if round(value, 2) == 0 else f'{value:+.2f}'.replace('-', '−'))
                    ax.text(centers[ci], zi, number, ha='center', va='center', color=INK,
                        weight='bold' if mi == 2 else 'normal')
                ns = f'{int(s.eligible_locations.iloc[0]):,}' if len(s) else '0'
                if not common_support:
                    ns += f' / {int(s.scored_locations.iloc[0]):,}' if len(s) else ' / 0'
                ax.text(centers[pi*4+3], zi, ns, ha='center', va='center', color=INK)
        ax.set(xlim=(0,17), ylim=(len(zones)-.5,-.5), yticks=range(len(zones)),
            yticklabels=['All' if z == 'all' else z for z in zones],
            xticks=centers, xticklabels=['Date', 'Duration', 'Total', 'Locations']*2)
        ax.xaxis.tick_top()
        ax.tick_params(axis='both', length=0, pad=6)
        ax.spines[:].set_visible(False)
        for i in (0, 4):
            for j, color in enumerate((DATE, DURATION)):
                ax.plot([edges[i+j]+.06, edges[i+j+1]-.06], [-.58, -.58],
                    lw=2, color=color, clip_on=False, solid_capstyle='butt')
        ax.get_yticklabels()[0].set_weight('bold')
        ax.axhline(.5, color=RULE, lw=.9)
        ax.axvline(8.5, color=RULE, lw=.8)
        fig.text(5.75/19, 18.15/height, 'Spatial validation', ha='center', color=INK, weight='bold')
        fig.text(14.25/19, 18.15/height, 'Later-year validation', ha='center', color=INK, weight='bold')
        fig.text(.52, 19.1/height, 'Reduction in exposure MAE (d) at daily Tmax ≥30 °C',
            ha='center', color=INK)
        contrasts = shown[shown.metric.eq('duration_minus_timing')].copy()
        limits = contrasts[['low','high']].to_numpy()
        lower, upper = float(np.nanmin(limits)), float(np.nanmax(limits))
        span = max(.1, upper-lower)
        for pi, (protocol, label, marker) in enumerate(PROTOCOLS):
            ax = axis(fig, (1.6+9*pi, 1.93, 7.4, 6.22), height, 'bc'[pi])
            _stripe_rows(ax, len(zones))
            ax.axhline(.5, color=RULE, lw=.9)
            q = contrasts[contrasts.protocol.eq(protocol)].set_index('en_zone').reindex(zones)
            finite = q.value.notna()
            _interval_points(ax, q[finite], np.arange(len(zones))[finite], horizontal=True,
                color=PROTOCOL_COLORS[protocol], marker=marker, hollow=pi == 1)
            ax.axvline(0, color=INK, lw=.8)
            ax.set(xlim=(min(0,lower)-.07*span,max(0,upper)+.07*span),
                ylim=(len(zones)-.5,-.5), yticks=range(len(zones)),
                yticklabels=['All' if z == 'all' else z for z in zones],
                xlabel='Duration − date contribution (d)')
            ax.get_yticklabels()[0].set_weight('bold')
            ax.set_title(['Spatial validation', 'Later-year validation'][pi], fontsize=12, pad=14, weight='bold')
            ax.tick_params(axis='y', length=0)
            _clean(ax, 'x')
        fig.text(.52, 9.58/height, 'Paired differences with pointwise 95% intervals', ha='center', color=INK)
        support_note = ('All scored locations were retained in every region. Counts are shown once per design. '
            if common_support else 'Location columns report retained and scored counts, respectively. ')
        caption = ('Fig. S3. Regional signed attribution of held-out exposure-error reduction at '
            'daily Tmax ≥30 °C. (a) Symmetric fixed-weather accounting of the reduction in absolute '
            'exposure error to flowering-date and window-duration corrections. The pooled reference uses retained '
            'dated-event dates or stage-assessment visit dates for the flowering proxy and milk stage. Visit dates '
            'indicate stage occupancy. Positive contributions improve agreement with the recorded-window indicator '
            'and negative contributions offset the gain. The date and duration components sum to the '
            'total before rounding. Table S2 defines the environmental zone codes. '
            f'{support_note}The workbook includes sequence counts, exclusions and complete intervals. '
            '(b, c) Direct paired duration-minus-date contribution estimates with pointwise 95% '
            'whole-weather-cell bootstrap interval lines, conditional on saved fits. Positive contrasts '
            'indicate a larger duration contribution on that cohort. The lower panels use identical '
            'horizontal scales. No regional dominance or significance claim is inferred from these '
            'pointwise intervals. Results for sparsely sampled regions are descriptive. '
            'An em dash denotes unavailable support. All four actual/counterfactual windows must be '
            'finite, positive-duration and inside the original weather horizon. The decomposition describes '
            'model-error differences under common weather and retains the native flowering definitions.')
        return _finish(stem, fig, [('signed_components_and_CI', shown), ('counterfactual_support', support),
            ('regional_paired_error_gains', tables['regional_gains'])],
            caption, keys=('attribution_summary','attribution_support','regional_gains'),
            panels=3, uncertainty='Direct paired duration-minus-date pointwise95%; no subgroup significance claim')


def _climate_tables(climate):
    gcms = climate['regional_gcm_responses']
    ensemble = climate['regional_ensemble_responses']
    q = gcms[gcms.en_zone.eq('all') & gcms.threshold_c.isin(THRESHOLDS) &
        gcms.scenario.isin(['ssp245','ssp585'])].copy()
    e = ensemble[ensemble.en_zone.eq('all') & ensemble.threshold_c.isin(THRESHOLDS) &
        ensemble.scenario.isin(['ssp245','ssp585'])].copy()
    if set(q.family) != set(FAMILIES) or set(e.family) != set(FAMILIES):
        raise ValueError('Future sensitivity requires exactly the two selected models')
    _unique(q, ['family','scenario','threshold_c','gcm'])
    _unique(e, ['family','scenario','threshold_c'])
    return q, e


def _historical_thresholds(tables):
    gains = tables['exposure_gains']
    historical = gains[gains.outcome.eq('exposure') & gains.threshold_c.isin(THRESHOLDS)].copy()
    scores = tables['exposure_scores']
    q = scores[scores.outcome.eq('exposure') & scores.threshold_c.isin(THRESHOLDS)
        & scores.metric.eq('mae_days')]
    keys = ['protocol', 'threshold_c']
    errors = q.pivot(index=keys, columns='family', values='value')
    changes = historical.pivot(index=keys, columns='metric', values='value').reindex(errors.index)
    # Compare the full-precision paired gains, before rounding any table cells.
    absolute = errors['T']-errors['linear_MLP']
    if not (np.allclose(changes.gain_days, absolute, atol=1e-10, rtol=0) and
            np.allclose(changes.gain_percent, 100*absolute/errors['T'], atol=1e-10, rtol=0)):
        raise ValueError('Historical threshold gains must reconcile with both saved model MAEs')
    return historical, errors


def build_thresholds(tables, climate, stem='figs4'):
    historical, errors = _historical_thresholds(tables)
    gcms, ensemble = _climate_tables(climate)
    if ensemble.sites.nunique() != 1 or gcms.sites.nunique() != 1 or ensemble.sites.iloc[0] != gcms.sites.iloc[0]:
        raise ValueError('All future thresholds/scenarios/models must share the same location support')
    sites = int(ensemble.sites.iloc[0])
    height = 19.8
    with plt.rc_context(common.STYLE):
        fig = canvas(height)
        fig.text(.5, 19.02/height, 'Historical MAE reduction with pointwise 95% intervals',
            ha='center', color=INK, weight='bold')
        fig.legend(handles=[_protocol_key(*p) for p in PROTOCOLS],
            loc='center', bbox_to_anchor=(.5, 18.32/height), ncol=2, frameon=False)
        for i, (metric, ylabel) in enumerate([
            ('gain_days', 'MAE reduction (d)'), ('gain_percent', 'MAE reduction (%)')]):
            ax = axis(fig, (2.+9.2*i, 13.15, 6.6, 4.35), height, 'ab'[i])
            for j, (protocol, _, marker) in enumerate(PROTOCOLS):
                q = historical[historical.protocol.eq(protocol) & historical.metric.eq(metric)].set_index('threshold_c').loc[THRESHOLDS]
                _interval_points(ax, q, np.arange(3)+(j-.5)*.16,
                    color=PROTOCOL_COLORS[protocol], marker=marker, hollow=j == 1)
            ax.axhline(0, color=INK, lw=.8)
            ax.set(xticks=range(3), xticklabels=THRESHOLDS, xlim=(-.4,2.4),
                xlabel='Daily Tmax threshold (°C)', ylabel=ylabel)
            _clean(ax)
        # Pair the absolute MAEs directly beneath the gain plots so the small
        # denominators at 35 °C can be seen alongside the percentage change.
        for y in (10.40, 9.73):
            fig.add_artist(Rectangle((.56/19, (y-.30)/height), 17.88/19, .60/height,
                transform=fig.transFigure, facecolor=ROW_TINT, edgecolor='none', zorder=0))
        fig.text(2.55/19, 11.10/height, 'MAE (d)', ha='center', va='center', weight='bold')
        for k, threshold in enumerate(THRESHOLDS):
            fig.text((6.95+4.48*k)/19, 11.10/height, f'{threshold} °C',
                ha='center', va='center', weight='bold')
        for j, (protocol, label, _) in enumerate(PROTOCOLS):
            y = (10.40-.67*j)/height
            fig.text(2.55/19, y, label, ha='center', va='center', color=PROTOCOL_COLORS[protocol])
            for k, threshold in enumerate(THRESHOLDS):
                row = errors.loc[(protocol, threshold)]
                fig.text((6.95+4.48*k)/19, y, f'{row["T"]:.2f} → {row["linear_MLP"]:.2f}',
                    ha='center', va='center')
        fig.text(.5, 8.92/height, 'Arrows show linear thermal → residual ML', ha='center', color=INK)
        fig.text(.5, 7.91/height, 'Projected exposure change and five-GCM range',
            ha='center', color=INK, weight='bold')
        future_limits = (min(0., float(np.floor(gcms.change_d.min()))),
                         max(1., float(np.ceil(gcms.change_d.max()))))
        for i, (scenario, label) in enumerate([('ssp245','SSP2–4.5'),('ssp585','SSP5–8.5')]):
            ax = axis(fig, (2.+9.2*i, 1.62, 6.6, 4.27), height, 'cd'[i])
            for j, family in enumerate(FAMILIES):
                for k, threshold in enumerate(THRESHOLDS):
                    q = gcms[gcms.scenario.eq(scenario) & gcms.family.eq(family) & gcms.threshold_c.eq(threshold)]
                    values = q.change_d.to_numpy()
                    x = k+(j-.5)*.32
                    ax.plot([x,x], [values.min(),values.max()], color=COLORS[family],
                        alpha=.22, lw=7, solid_capstyle='round', zorder=1)
                    ax.plot([x,x], [values.min(),values.max()], color=COLORS[family],
                        alpha=.9, lw=1.15, solid_capstyle='round', zorder=2)
                    ax.scatter(x+np.linspace(.065,.145,len(values)), values, color=COLORS[family],
                        s=11, linewidth=0, zorder=3, alpha=.8)
                    row = ensemble[ensemble.scenario.eq(scenario) & ensemble.family.eq(family) &
                        ensemble.threshold_c.eq(threshold)].iloc[0]
                    if not np.isclose(values.mean(),row.change_d,atol=1e-10,rtol=0):
                        raise ValueError('Saved climate mean differs from its GCM values')
                    ax.plot(x,row.change_d, marker=MODEL_MARKERS[family], color=COLORS[family], ms=5.3, lw=0, zorder=4)
            ax.set(xticks=range(3), xticklabels=THRESHOLDS, xlim=(-.4,2.4),
                xlabel='Daily Tmax threshold (°C)', ylabel='Future − baseline exposure (d)',
                ylim=future_limits, yticks=np.linspace(*future_limits, 6))
            ax.set_title(label, fontsize=12, pad=14)
            ax.axhline(0, color=INK, lw=.8)
            _clean(ax)
        fig.legend(handles=[Line2D([], [], marker=MODEL_MARKERS[f], ls='', color=COLORS[f],
            label=NAMES[f]) for f in FAMILIES], loc='center',
            bbox_to_anchor=(.5, 7.12/height), ncol=2, frameon=False)
        caption = ('Fig. S4. Heat-threshold and climate-scenario sensitivity. (a, b) Paired absolute '
            'and relative reductions in held-out recorded-window exposure MAE at daily Tmax ≥25, '
            '30 and 35 °C for spatial and later-year validation. The pooled reference uses retained dated-event '
            'dates or stage-assessment visit dates, which indicate stage occupancy. Thin interval lines show pointwise '
            '95% whole-weather-cell bootstrap intervals conditional on frozen fits. The table gives the '
            'corresponding MAEs for linear thermal and residual ML, respectively. Gains use unrounded MAEs. '
            '(c, d) Simulated future-minus-baseline '
            'exposure changes under SSP2–4.5 and SSP5–8.5, from 1995–2014 to 2041–2060, on the same '
            f'{sites:,} retained 0.1° ERA5-Land cells. Small dots show individual GCMs. Large circles and '
            'squares show five-GCM means for linear thermal and residual ML, respectively. Small GCM points '
            'span the full GCM ranges. These ranges are '
            'descriptive ensemble spreads. Both scenarios use each ERA5-Land cell’s rounded median observed '
            'sowing day of year and the reference-climate calibration specified in Methods. Absolute baseline/future '
            'exposures, paired MAEs, all threshold estimates and support accompany the workbook. '
            'The historical panels measure agreement with the recorded-window indicator. Future differences quantify '
            'projection sensitivity to phenology correction. Exposure is fractional hot-day overlap with '
            'source-qualified flowering-proxy-to-milk windows.')
        return _finish(stem, fig, [('historical_error_gains', historical),
            ('historical_absolute_MAEs', tables['exposure_scores']), ('historical_window_support', tables['window_support']),
            ('future_GCM_sensitivity', gcms), ('future_ensemble_sensitivity', ensemble)],
            caption, keys=('exposure_gains','exposure_scores','window_support'),
            climate_keys=('regional_gcm_responses','regional_ensemble_responses'), panels=4,
            historical_uncertainty='Pointwise95% bootstrap CI', future_uncertainty='Five-GCM full range; not CI')


def build_all(tables=None, climate=None):
    if tables is None:
        from .two_model_statistics import prepare
        tables = prepare()
    if climate is None:
        from .two_model_climate import prepare
        climate = prepare()
    from .two_model_cold_figures import build as build_cold
    return [build_robustness(tables), build_windows(tables), build_attribution(tables),
            build_thresholds(tables, climate), build_cold()]


if __name__ == '__main__':
    build_all()
