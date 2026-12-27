"""Paired accuracy gains on identical, source-qualified recorded windows.

Positive gain means a smaller absolute error than the fitted beta model. Sequence
comparisons are averaged within source-specific observation locations before
inference. A shared whole-weather-cell bootstrap retains paired axes, models and
regions; neither records nor the four model summaries are independent replicates.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from data_paths import dataset_file
from research.iowa_beta_qc.data import BASE, ROOT, sha

EVIDENCE = ROOT / 'data/simulation_results/earths_future_revision_20261101'
OUT = EVIDENCE / 'accuracy_exposure'
FAMILIES = ['T', 'nonlinear_T', 'residual_RF', 'residual_MLP', 'thermal_transformer']
BASELINE = 'nonlinear_T'
PROTOCOLS = ('spatial', 'temporal_2011')
MODELS = [f for f in FAMILIES if f != BASELINE]
METRICS = ['flowering', 'duration', 'exposure']
GAIN_COLUMNS = [f'{f}__{metric}_gain_days' for f in MODELS for metric in METRICS]
QUADRANTS = (
    'both_improve', 'phenology_improves_exposure_worsens',
    'phenology_worsens_exposure_improves', 'both_worsen',
    'phenology_tie_exposure_improves', 'phenology_tie_exposure_worsens',
    'phenology_improves_exposure_tie', 'phenology_worsens_exposure_tie', 'both_tie',
)
SEED = 20261110
REPLICATES = 4000


def paired_gains(records, units, *, thresholds=(25, 30, 35)):
    """Return wide paired sequence gains and explicit common-support counts."""
    keys = ['u', 'protocol', 'threshold_c']
    if records.duplicated(keys).any() or units.u.duplicated().any():
        raise ValueError('Repeated record or unit identity')
    wanted = records[records.threshold_c.isin(thresholds) & records.protocol.isin(PROTOCOLS)].copy()
    fields = ['u', 'source', 'weather_cell', 'en_zone', 'latitude', 'longitude']
    x = wanted.merge(units[fields], on='u', how='left', validate='many_to_one',
        suffixes=('', '_unit'), indicator=True)
    if not x._merge.eq('both').all():
        raise ValueError('Recorded window missing unit identity')
    for field in ['source', 'weather_cell', 'en_zone']:
        if not x[field].eq(x[field + '_unit']).all():
            raise ValueError('Recorded window and unit identity differ: ' + field)
    if not np.isfinite(x[['latitude', 'longitude']].to_numpy(float)).all():
        raise ValueError('Finite observation coordinates required')
    x['location_id'] = [f'{s}:{lat:.6f}:{lon:.6f}' for s, lat, lon in
        x[['source', 'latitude', 'longitude']].itertuples(index=False, name=None)]
    observed = x[['observed_start', 'observed_end']].to_numpy(float)
    common = (np.isfinite(observed).all(axis=1) & (observed[:, 1] > observed[:, 0])
        & (observed[:, 0] >= 0))
    for family in FAMILIES:
        columns = [family + '_start', family + '_end', family + '_exposure_error_days']
        model = x[columns].to_numpy(float)
        common &= np.isfinite(model).all(axis=1) & (model[:, 1] > model[:, 0]) & (model[:, 0] >= 0)
        if family + '_window_available' in x:
            common &= x[family + '_window_available'].eq(True).to_numpy()
    x['common_finite'] = common
    support = x.groupby(['protocol', 'threshold_c'], sort=True).agg(
        eligible_sequences=('u', 'size'), common_sequences=('common_finite', 'sum')).reset_index()
    support['excluded_sequences'] = support.eligible_sequences - support.common_sequences
    q = x[x.common_finite].copy()
    observed_duration = q.observed_end.to_numpy(float) - q.observed_start.to_numpy(float)
    errors = {}
    for family in FAMILIES:
        errors[family] = np.column_stack([
            q[family + '_start'].to_numpy(float) - q.observed_start.to_numpy(float),
            q[family + '_end'].to_numpy(float) - q[family + '_start'].to_numpy(float) - observed_duration,
            q[family + '_exposure_error_days'].to_numpy(float)])
    for family in MODELS:
        gain = abs(errors[BASELINE]) - abs(errors[family])
        for j, metric in enumerate(METRICS):
            q[f'{family}__{metric}_gain_days'] = gain[:, j]
    identity = ['u', 'protocol', 'threshold_c', 'source', 'location_id', 'weather_cell',
        'en_zone', 'latitude', 'longitude', 'observed_start', 'observed_end']
    identity += [c for c in ['unit', 'year', 'country'] if c in q]
    return q[identity + GAIN_COLUMNS].sort_values(keys).reset_index(drop=True), support


def location_gains(sequences):
    """Average sequence gains within location, retaining equal-location weights."""
    identity = ['protocol', 'threshold_c', 'location_id']
    attributes = ['source', 'weather_cell', 'en_zone', 'latitude', 'longitude']
    if not sequences.groupby(identity)[attributes].nunique().eq(1).all().all():
        raise ValueError('An observation location spans multiple cells, regions or sources')
    grouped = sequences.groupby(identity, sort=True)
    locations = grouped[GAIN_COLUMNS].mean().join(grouped[attributes].first())
    locations['n_sequences'] = grouped.size()
    return locations.reset_index()


def quadrant_labels(x, y):
    """Nine disjoint categories: four strict quadrants and all exact axis ties."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.shape != y.shape or not np.isfinite(np.c_[x, y]).all():
        raise ValueError('Aligned finite paired gains required')
    signs = [(1, 1), (1, -1), (-1, 1), (-1, -1), (0, 1), (0, -1), (1, 0), (-1, 0), (0, 0)]
    output = np.empty(x.shape, dtype=object)
    sx, sy = np.sign(x), np.sign(y)
    for label, (a, b) in zip(QUADRANTS, signs):
        output[(sx == a) & (sy == b)] = label
    return output


def _draw_counts(cells, replicates, seed):
    if replicates < 1 or len(cells) < 1:
        raise ValueError('Positive bootstrap replication and nonempty weather cells required')
    rng = np.random.default_rng(seed)
    # Multinomial cell multiplicities are exactly whole-cell resampling with replacement.
    return rng.multinomial(len(cells), np.full(len(cells), 1 / len(cells)), size=replicates)


def _weighted_cell_means(frame, values, cells, counts):
    values = np.asarray(values, float)
    if values.ndim != 2 or values.shape[0] != len(frame) or not np.isfinite(values).all():
        raise ValueError('Finite aligned location values required')
    cell_index = pd.Index(cells).get_indexer(frame.weather_cell.astype(str))
    if (cell_index < 0).any():
        raise ValueError('A location is absent from shared weather-cell support')
    used, code = np.unique(cell_index, return_inverse=True)
    totals = np.zeros((len(used), values.shape[1]))
    np.add.at(totals, code, values)
    denominators = np.bincount(code, minlength=len(used))
    draws = counts[:, used] @ totals
    denom_draws = counts[:, used] @ denominators
    with np.errstate(divide='ignore', invalid='ignore'):
        draws = draws / denom_draws[:, None]
    return values.mean(axis=0), draws


def shared_cell_bootstrap(frame, values, *, replicates=REPLICATES, seed=SEED):
    """Return equal-location point estimates and jointly paired bootstrap means."""
    cells = np.sort(frame.weather_cell.astype(str).unique())
    return _weighted_cell_means(frame, values, cells, _draw_counts(cells, replicates, seed))


def summarize_locations(locations, *, replicates=REPLICATES, seed=SEED):
    """Joint gains and quadrant fractions with one shared draw set per protocol."""
    joint, quadrants = [], []
    for protocol_i, (protocol, protocol_frame) in enumerate(locations.groupby('protocol', sort=True)):
        cells = np.sort(protocol_frame.weather_cell.astype(str).unique())
        counts = _draw_counts(cells, replicates, seed + protocol_i)
        for threshold, threshold_frame in protocol_frame.groupby('threshold_c', sort=True):
            for region in ['all', *sorted(threshold_frame.en_zone.unique())]:
                q = threshold_frame if region == 'all' else threshold_frame[threshold_frame.en_zone.eq(region)]
                column_values, descriptors = [], []
                for family in MODELS:
                    y = q[f'{family}__exposure_gain_days'].to_numpy()
                    for timing in ['flowering', 'duration']:
                        x = q[f'{family}__{timing}_gain_days'].to_numpy()
                        labels = quadrant_labels(x, y)
                        column_values += [x, y]
                        descriptors += [(family, timing, 'x'), (family, timing, 'y')]
                        for category in QUADRANTS:
                            column_values.append((labels == category).astype(float))
                            descriptors.append((family, timing, category))
                point, draws = _weighted_cell_means(q, np.column_stack(column_values), cells, counts)
                finite_draws = np.isfinite(draws[:, 0])
                low, high = np.nanquantile(draws, [.025, .975], axis=0)
                stats = {key: (float(point[j]), float(low[j]), float(high[j])) for j, key in enumerate(descriptors)}
                denominator = dict(protocol=protocol, threshold_c=int(threshold), en_zone=region,
                    observation_locations=len(q), weather_cells=q.weather_cell.nunique(),
                    sequences=int(q.n_sequences.sum()), bootstrap_draws=replicates,
                    valid_bootstrap_draws=int(finite_draws.sum()),
                    small_support=q.weather_cell.nunique() < 20)
                for family in MODELS:
                    for timing in ['flowering', 'duration']:
                        x, xl, xh = stats[(family, timing, 'x')]
                        y, yl, yh = stats[(family, timing, 'y')]
                        joint.append(dict(**denominator, family=family, baseline=BASELINE, timing_metric=timing,
                            phenology_gain_days=x, x_low=xl, x_high=xh,
                            exposure_gain_days=y, y_low=yl, y_high=yh,
                            paired_axes_bootstrap_covariance=float(np.cov(draws[finite_draws][:,
                                [descriptors.index((family, timing, 'x')), descriptors.index((family, timing, 'y'))]],
                                rowvar=False, ddof=1)[0, 1]) if finite_draws.sum() > 1 else 0.))
                        for category in QUADRANTS:
                            fraction, lower, upper = stats[(family, timing, category)]
                            quadrants.append(dict(**denominator, family=family, baseline=BASELINE, timing_metric=timing,
                                quadrant=category, location_count=int(round(fraction * len(q))),
                                fraction=fraction, low=lower, high=upper))
    return pd.DataFrame(joint), pd.DataFrame(quadrants)


def _write_csv(out, filename, table):
    table.to_csv(out / filename, index=False,
        compression={'method': 'gzip', 'mtime': 0} if filename.endswith('.gz') else None)


def prepare(out=OUT, *, replicates=REPLICATES, seed=SEED):
    """Build inspectable evidence tables and source/output hash receipts."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    records_path = EVIDENCE / 'observations/native_exposure_records.csv.gz'
    units_path = dataset_file(BASE, 'units.csv.gz')
    records, units = pd.read_csv(records_path), pd.read_csv(units_path)
    sequences, support = paired_gains(records, units)
    locations = location_gains(sequences)
    joint, quadrants = summarize_locations(locations, replicates=replicates, seed=seed)
    source_support = sequences.groupby(['protocol', 'threshold_c', 'source']).agg(
        sequences=('u', 'size'), observation_locations=('location_id', 'nunique'),
        weather_cells=('weather_cell', 'nunique')).reset_index()
    tables = dict(sequence_gains=sequences, location_gains=locations, common_support=support,
        source_support=source_support, joint_means=joint, quadrant_fractions=quadrants)
    files = {}
    for name, table in tables.items():
        filename = name + ('.csv.gz' if name in ['sequence_gains', 'location_gains'] else '.csv')
        _write_csv(out, filename, table)
        files[filename] = sha(out / filename)
    source_hashes = {str(p.relative_to(ROOT)): sha(p) for p in [records_path, units_path, Path(__file__)]}
    metadata = dict(
        primary_threshold_c=30, sensitivity_thresholds_c=[25, 35],
        baseline=BASELINE, models=MODELS, protocols=sorted(sequences.protocol.unique()),
        gain_definition='abs(beta error) minus abs(model error); positive means smaller error',
        flowering_error='model flowering date minus source recorded flowering date',
        duration_error='model (milk minus flowering) minus recorded (milk minus flowering)',
        exposure_error='archived count error of days with daily Tmax at or above threshold within recorded and model windows',
        support='All outcomes and all five fitted models use identical finite, available recorded windows within each protocol and threshold',
        aggregation='Sequence gains averaged within source-specific coordinate location, then equal-location means and fractions',
        location_identity='source:latitude:longitude; coordinates rounded to six decimal places',
        uncertainty='Pointwise percentile 95% shared whole-weather-cell bootstrap intervals; all locations in a selected cell retained',
        bootstrap_replicates=replicates, bootstrap_seed=seed,
        shared_draw_scope='One cell draw set per protocol, shared over thresholds, all outcomes, models, regions and quadrant indicators',
        regional_draws='Regional estimates use the same global cell multiplicities; draws without a regional location are undefined and excluded',
        ties='Exact zero location-mean gain; nine disjoint sign categories retain the direction of the untied axis',
        small_support='Regions with fewer than 20 weather cells flagged; cell counts and valid bootstrap draws accompany every estimate',
        interpretation='Conditional association of fixed-model accuracy improvements; no causal link, posterior probability, crop injury or common biological onset is inferred',
        native_target_qualification='Recorded DWD male-flowering onset and milk events and C2D2 flowering/milk assessments retain source-specific definitions; harmonized labels do not establish identical biological events',
        figure_region_selection='Three spatial regions with the most observation locations at 30 C, plus all-region means; complete regions and later-year estimates retained in tables')
    denominators = joint[joint.threshold_c.eq(30) & joint.family.eq(MODELS[0]) &
        joint.timing_metric.eq('flowering')][['protocol', 'en_zone', 'sequences',
        'observation_locations', 'weather_cells', 'valid_bootstrap_draws', 'small_support']].to_dict('records')
    all_30 = joint[joint.threshold_c.eq(30) & joint.en_zone.eq('all')]
    verification = dict(complete=True, source_sha256=source_hashes, output_sha256=files,
        metadata=metadata, denominators=denominators,
        checks=dict(common_gain_values_finite=bool(np.isfinite(sequences[GAIN_COLUMNS]).all().all()),
            no_duplicate_sequences=not sequences.duplicated(['protocol', 'threshold_c', 'u']).any(),
            no_duplicate_locations=not locations.duplicated(['protocol', 'threshold_c', 'location_id']).any(),
            quadrant_fractions_sum_to_one=bool(np.allclose(quadrants.groupby(
                ['protocol', 'threshold_c', 'en_zone', 'family', 'timing_metric']).fraction.sum(), 1)),
            all_primary_global_draws_defined=bool(all_30.valid_bootstrap_draws.eq(replicates).all())))
    summary = dict(**verification, common_support=support.to_dict('records'),
        source_denominators=source_support.to_dict('records'),
        primary_global_means=all_30.to_dict('records'),
        primary_global_quadrants=quadrants[quadrants.threshold_c.eq(30) & quadrants.en_zone.eq('all')].to_dict('records'))
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    verification['output_sha256'] = {**files, 'summary.json': sha(out / 'summary.json')}
    (out / 'verification.json').write_text(json.dumps(verification, indent=2) + '\n')
    return tables


def build_figure(stem='stat_accuracy_exposure'):
    """Export the native-size two-panel spatial joint-gain figure and source data."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from plotting import common
    from .figures import canvas, axis, PUBLICATION

    if not (OUT / 'verification.json').exists():
        prepare()
    joint = pd.read_csv(OUT / 'joint_means.csv')
    quadrants = pd.read_csv(OUT / 'quadrant_fractions.csv')
    locations = pd.read_csv(OUT / 'location_gains.csv.gz')
    support = pd.read_csv(OUT / 'common_support.csv')
    source_support = pd.read_csv(OUT / 'source_support.csv')
    receipt = json.loads((OUT / 'verification.json').read_text())
    bootstrap_replicates = receipt['metadata']['bootstrap_replicates']
    spatial = joint[joint.protocol.eq('spatial') & joint.threshold_c.eq(30)]
    region_support = spatial[spatial.family.eq(MODELS[0]) & spatial.timing_metric.eq('flowering') & spatial.en_zone.ne('all')]
    selected = region_support.nlargest(3, 'observation_locations').en_zone.tolist()
    regions = ['all', *selected]
    markers = dict(zip(regions, ['D', 'o', 's', '^']))
    names = dict(T='Linear thermal', residual_RF='RF', residual_MLP='MLP', thermal_transformer='Transformer')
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
            'All five models and all outcomes share identical recorded sequences within each protocol. '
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
        return common._finish(PUBLICATION, stem, fig,
            [('plotted_joint_means', plotted), ('all_joint_means', joint), ('quadrant_fractions', quadrants),
                ('location_gains', locations), ('common_support', support), ('source_support', source_support)], caption,
            inputs=[OUT / 'joint_means.csv', OUT / 'quadrant_fractions.csv', OUT / 'location_gains.csv.gz',
                OUT / 'common_support.csv', OUT / 'source_support.csv', OUT / 'summary.json', OUT / 'verification.json', Path(__file__)],
            extra=dict(revision='earths_future_revision_20261101', primary_threshold_c=30,
                selected_regions=regions, bootstrap_replicates=bootstrap_replicates,
                stage_labels='Source-specific recorded flowering and milk dates; no exact onset equivalence'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--figure', action='store_true')
    parser.add_argument('--replicates', type=int, default=REPLICATES)
    args = parser.parse_args()
    tables = prepare(replicates=args.replicates)
    print(tables['joint_means'].query('threshold_c == 30 and en_zone == "all"').to_string(index=False))
    if args.figure:
        print(build_figure())


if __name__ == '__main__':
    main()
