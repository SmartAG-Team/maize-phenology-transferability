"""Coverage and processing figures from the source-tagged Iowa observation table."""

from pathlib import Path

import matplotlib.pyplot as plt

from matplotlib.colors import BoundaryNorm, ListedColormap

from matplotlib.lines import Line2D

from matplotlib.patches import Polygon

from matplotlib.ticker import StrMethodFormatter

import numpy as np

import pandas as pd

import shapefile

from .error_figures import MAP_BOUNDARY_NOTE

def _inputs():
    from plotting.common import ROOT
    base = ROOT / 'data/phen_ob/dwd_c2d2_iowa_qc_20261029'
    return base, [base / name for name in ['phenology_observations.csv', 'observation_audit.csv.gz',
        'c2d2_daily_audit.csv.gz', 'verification.json']]

def _stage_order(values):
    order = ['VE', *[f'V{i}' for i in range(1, 10)], 'VT', *[f'R{i}' for i in range(1, 7)]]
    return [s for s in order if s in set(values)]

def coverage_tables():
    from plotting.common import ROOT, TO_MAP
    _, paths = _inputs()
    data = pd.read_csv(paths[0], low_memory=False)
    data['observation_year'] = pd.to_datetime(data.observation_date).dt.year
    annual = data.groupby(['source', 'observation_year']).size().rename('records').reset_index().rename(columns={'observation_year': 'year'})
    stages = _stage_order(data.stage)
    index = pd.MultiIndex.from_product([['DWD', 'C2D2'], stages], names=['source', 'stage'])
    counts = data.groupby(['source', 'stage']).size().reindex(index, fill_value=0).rename('records').reset_index()
    counts['stage_index'] = counts.stage.map(dict(zip(stages, range(len(stages)))))
    located = data.dropna(subset=['lat', 'lon'])
    points = located.groupby(['source', 'lat', 'lon']).agg(
        site_identifiers=('site', 'nunique'),
        records=('stage', 'size'), observation_years=('observation_year', 'nunique'),
        first_observation_year=('observation_year', 'min'),
        last_observation_year=('observation_year', 'max')).reset_index()
    points['x_m'], points['y_m'] = TO_MAP.transform(points.lon, points.lat)
    inventory = data.groupby('source').agg(records=('stage', 'size'), site_identifiers=('site', 'nunique'),
        missing_coordinates=('lat', lambda s: int(s.isna().sum()))).reset_index()
    assert counts.groupby('source').records.sum().to_dict() == data.source.value_counts().to_dict()
    assert annual.groupby('source').records.sum().to_dict() == data.source.value_counts().to_dict()
    return data, annual, counts, points, inventory, [*paths, Path(__file__)]

def sowing_date_tables(data):
    sequences = data[['source', 'site', 'year', 'planting_date']].drop_duplicates().copy()
    sequences['sowing_date'] = pd.to_datetime(sequences.planting_date, errors='coerce')
    availability = sequences.groupby('source').sowing_date.agg(
        planting_sequences='size', known_sowing_dates='count').reset_index()
    sequences = sequences.dropna(subset=['sowing_date']).copy()
    sequences['sowing_doy'] = sequences.sowing_date.dt.dayofyear
    sequences['sowing_date'] = sequences.sowing_date.dt.strftime('%Y-%m-%d')
    edges = np.arange(.5, 371, 10)
    rows = []
    for source, frame in sequences.groupby('source'):
        counts, _ = np.histogram(frame.sowing_doy, bins=edges)
        assert counts.sum() == len(frame)
        rows.extend(dict(source=source, lower_doy=left, upper_doy=right,
            planting_sequences=int(n), percent=100 * n / len(frame))
            for left, right, n in zip(edges[:-1], edges[1:], counts))
    return sequences, pd.DataFrame(rows), availability

def figure2(base):
    from plotting.common import WIDTH, FONT, DPI, STYLE, BASEMAP, TO_MAP, _axis, _finish
    data, annual, counts, points, inventory, paths = coverage_tables()
    sowing, sowing_histogram, sowing_availability = sowing_date_tables(data)
    height = 21.2
    colors = {'DWD': '#0072B2', 'C2D2': '#D5A142'}
    low, high = points[['x_m', 'y_m']].min().to_numpy() - 130000, points[['x_m', 'y_m']].max().to_numpy() + 130000
    map_width = 9.0
    map_height = map_width * (high[1] - low[1]) / (high[0] - low[0])
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(WIDTH / 2.54, height / 2.54), dpi=DPI)
        map_bottom = 12.5
        ax = _axis(fig, .7, map_bottom, map_width, map_height, height, 'a')
        ax.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), aspect='equal', xticks=[], yticks=[])
        ax.set_facecolor('#F5F8FA')
        with shapefile.Reader(str(BASEMAP)) as reader:
            for record in reader.iterShapeRecords():
                xy = np.asarray(record.shape.points)
                starts = list(record.shape.parts) + [len(xy)]
                for start, end in zip(starts[:-1], starts[1:]):
                    ring = xy[start:end]
                    if len(ring) < 3 or ring[:, 0].max() < -15 or ring[:, 0].min() > 35 or ring[:, 1].max() < 32 or ring[:, 1].min() > 64:
                        continue
                    x, y = TO_MAP.transform(ring[:, 0], ring[:, 1])
                    ax.add_patch(Polygon(np.c_[x, y], facecolor='white', edgecolor='#9AA6AD', linewidth=.4, zorder=0))
        lower, upper = 1, int(points.observation_years.max())
        year_edges = [.5, 1.5, 2.5, 5.5, 10.5, 20.5, 45.5]
        year_labels = ['1', '2', '3–5', '6–10', '11–20', '21–45']
        year_colors = [plt.get_cmap('viridis')(value) for value in np.linspace(0, 1, 6)]
        norm = BoundaryNorm(year_edges, len(year_colors))
        for source, marker in [('DWD', 'o'), ('C2D2', 's')]:
            q = points[points.source.eq(source)].sort_values('observation_years', kind='stable')
            marks = ax.scatter(q.x_m, q.y_m, c=q.observation_years, cmap=ListedColormap(year_colors), norm=norm,
                s=7 if source == 'DWD' else 10, marker=marker, edgecolors='white', linewidths=.15, zorder=3)
        sx, sy = TO_MAP.transform(4, 37)
        assert not (points.x_m.between(sx - 30000, sx + 530000) & points.y_m.between(sy - 30000, sy + 200000)).any()
        ax.plot([sx, sx + 500000], [sy, sy], color='#273941', linewidth=1.2)
        for x in [sx, sx + 500000]:
            ax.plot([x, x], [sy - 15000, sy + 15000], color='#273941', linewidth=.7)
        ax.text(sx + 250000, sy + 35000, '500 km', ha='center', va='bottom', fontsize=FONT)
        bar = fig.colorbar(marks, cax=fig.add_axes([.7 / WIDTH, 11.4 / height, 9.0 / WIDTH, .27 / height]), orientation='horizontal')
        bar.ax.xaxis.set_label_position('top')
        bar.set_label('Number of observation years', fontsize=FONT, labelpad=3)
        bar.set_ticks([1, 2, 4, 8, 15, 33], labels=year_labels)
        a = _axis(fig, 2.5, 2.0, 6.7, 6.3, height, 'c')
        c = _axis(fig, 12.0, 10.3, 5.8, 10.0, height, 'b')
        d = _axis(fig, 12.0, 2.0, 5.8, 5.8, height, 'd')
        for source, offset in [('DWD', -.2), ('C2D2', .2)]:
            q = annual[annual.source.eq(source)]
            a.bar(q.year + offset, q.records, width=.38, color=colors[source])
            q = counts[counts.source.eq(source)]
            c.barh(q.stage_index + offset, q.records, height=.38, color=colors[source])
            q = sowing_histogram[sowing_histogram.source.eq(source)]
            d.stairs(q.planting_sequences, np.r_[q.lower_doy.to_numpy(), q.upper_doy.iloc[-1]],
                color=colors[source], linewidth=1.2)
        max_year = max(10000, int(np.ceil(annual.records.max() / 2000) * 2000))
        a.set(xlim=(1980, 2026), xticks=[1980, 1995, 2010, 2025], ylim=(0, max_year),
            yticks=np.linspace(0, max_year, 5), xlabel='Observation year', ylabel='Number of observations')
        a.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
        a.xaxis.set_major_formatter(StrMethodFormatter('{x:.0f}'))
        order = _stage_order(data.stage)
        c.set_yticks(range(len(order)), order)
        c.set(ylim=(len(order) - .4, -.6), xlim=(0, 50000), xticks=[0, 25000, 50000],
            xlabel='Number of observations', ylabel='Iowa stage')
        c.xaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
        ymax = max(5000, int(np.ceil(sowing_histogram.planting_sequences.max() / 5000) * 5000))
        d.set(xlim=(50, 220), xticks=[60, 90, 120, 150, 180, 210], ylim=(0, ymax),
            yticks=np.arange(0, ymax + 1, 5000), xlabel='Reported sowing date (DOY)', ylabel='Count')
        d.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
        for axis, direction in [(a, 'y'), (c, 'x'), (d, 'y')]:
            axis.set_axisbelow(True)
            axis.grid(axis=direction, color='#E7EBED', linewidth=.6)
        fig.legend(handles=[Line2D([], [], marker=marker, color=colors[source], markersize=4.5,
            markerfacecolor='#607D8B', markeredgecolor='#607D8B', linewidth=1.2, label=source)
            for source, marker in [('DWD', 'o'), ('C2D2', 's')]],
            loc='upper center', bbox_to_anchor=(.5, .65 / height), ncol=2, frameon=False,
            borderaxespad=0, borderpad=0, handlelength=1.6, columnspacing=2)
        missing = int(data.lat.isna().sum())
        caption = ('Fig. 2. Observation coverage. '
            '(a) DWD circles and C2D2 squares, coloured by distinct observation-year counts per location; '
            f'{missing:,} unlocated records omitted. '
            '(b) Counts by Iowa stage. (c) Annual counts. '
            '(d) Unique source/site/year/planting sequences by sowing date in 10-day bins, restricted to 1 March–31 July. '
            'DOY: day of year. Basemap: Natural Earth 1:50m. ' + MAP_BOUNDARY_NOTE)
        return _finish(base, 'fig2', fig, [('coverage_points', points), ('source_inventory', inventory),
            ('annual_observation_counts', annual), ('stage_observation_counts', counts),
            ('sowing_sequences', sowing), ('sowing_doy_distribution', sowing_histogram),
            ('sowing_date_availability', sowing_availability)], caption,
            inputs=paths, extra=dict(dataset='First-stage-per-site-year Iowa source table',
                selection_rule='Earliest observation date per source/site/year/stage',
                plotted_records=len(data), source_record_counts=data.source.value_counts().to_dict(),
                projection_epsg=3035, year_colorbar_label='Number of observation years',
                year_colorbar_label_position='above', observation_year_count_limits=[lower, upper],
                year_colorbar_boundaries=year_edges, year_colorbar_labels=year_labels,
                year_colorbar_colors=[list(value) for value in year_colors],
                panel_layout={'upper_left': '(a)', 'upper_right': '(b)', 'lower_left': '(c)', 'lower_right': '(d)'},
                repeated_year_weighting='Distinct observation_date calendar years per source/latitude/longitude; co-located trial groups pooled',
                sowing_date_weighting='One value per unique source/site/year/planting_date sequence',
                sowing_bin_width_days=10, sowing_y_axis='Count of planting sequences',
                missing_coordinate_records=missing, stage_labels=order,
                all_observations_in_count_panels=True))

def figure3(base):
    from plotting.common import WIDTH, FONT, DPI, STYLE, _axis, _finish
    from observations.curation import EXCLUDED_STAGES
    from plotting.diagrams import _diagram
    _, paths = _inputs()
    audit = pd.read_csv(paths[1], low_memory=False)
    audit = audit[~audit.stage_excluded & ~audit.sowing_date_outside_window].copy()
    c2 = pd.read_csv(paths[2], low_memory=False)
    c2['source_locator'] = 'ID=' + c2.ID.astype(str) + ';csv_line=' + c2.source_row.astype(str)
    audit = audit.merge(c2[['source_locator', 'stage_source_priority']], on='source_locator', how='left', validate='one_to_one')
    keys = ['site', 'year', 'planting_date']
    usable = audit[audit.days_after_planting.between(0, 366) & audit.planting_date.notna()
        & ~audit.Iowa_raw.isin(EXCLUDED_STAGES)]
    dwd_groups = usable[usable.source.eq('DWD') & usable.retained_first_stage
        & usable.days_after_planting.le(180)].groupby(keys).size()
    dwd_key = dwd_groups[dwd_groups.eq(7)].index[0]
    c = usable[usable.source.eq('C2D2') & usable.lat.notna()]
    groups = c.groupby(keys).agg(n=('stage', 'size'), stages=('stage', 'nunique'),
        reproductive_stages=('stage', lambda v: v[v.str.startswith('R')].nunique()),
        final_rank=('Iowa_rank', 'max'),
        has_max=('stage_source_priority', lambda v: v.eq(1).any()), adjusted=('monotonic_adjusted', 'sum'))
    eligible = groups[groups.n.between(5, 15) & groups.stages.ge(4) & groups.has_max
        & groups.adjusted.gt(0) & groups.final_rank.eq(36)].sort_values(
            ['reproductive_stages', 'stages', 'n'], ascending=[False, False, True], kind='stable')
    if eligible.empty:
        raise ValueError('A C2D2 sequence reaching R6 with maximum-stage records and a chronology adjustment is required')
    c2_key = eligible.index[0]
    def example(source, key):
        return usable[usable.source.eq(source) & usable.site.eq(key[0]) & usable.year.eq(key[1]) & usable.planting_date.eq(key[2])].sort_values(['observation_date', 'Iowa_rank'])
    examples = [('DWD', example('DWD', dwd_key)), ('C2D2', example('C2D2', c2_key))]
    end = max(180, int(np.ceil(max(frame.days_after_planting.max() for _, frame in examples) / 30) * 30))
    height = 20.5
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(WIDTH / 2.54, height / 2.54), dpi=DPI)
        for i, (source, frame) in enumerate(examples):
            ax = _axis(fig, 2.4, 14.3 if i == 0 else 8.0, 15.6, 4.5, height, chr(97 + i))
            order = _stage_order(list(frame.stage) + list(frame.Iowa_raw))
            lookup = dict(zip(order, range(len(order))))
            color = '#0072B2' if source == 'DWD' else '#D5A142'
            if source == 'C2D2':
                ax.scatter(frame.days_after_planting, frame.Iowa_raw.map(lookup), s=24,
                    facecolors='white', edgecolors='#7F8B93', zorder=3, label='Before chronology check')
                ax.plot(frame.days_after_planting, frame.stage.map(lookup), color=color,
                    linestyle='--', linewidth=1., label='Nondecreasing sequence')
            selected = frame[frame.retained_first_stage]
            ax.scatter(selected.days_after_planting, selected.stage.map(lookup), s=28,
                marker='o' if source == 'DWD' else 's', color=color, zorder=4,
                label='DWD' if source == 'DWD' else 'C2D2')
            ax.set(xlim=(0, end), xticks=range(0, end + 1, 30), ylim=(-.5, len(order) - .2),
                yticks=range(len(order)), yticklabels=order, ylabel='Iowa stage', xlabel='Time after sowing (d)')
            ax.legend(loc='upper left', frameon=False, fontsize=FONT)
        label, box, arrow, nodes, edges, verify = _diagram(fig, WIDTH, height)
        label('(c)', .5, 6.5, ha='left')
        box('DWD_input', .5, 4.85, 8.7, 1.2, 'DWD: BBCH stage + onset date', edge='#0072B2')
        box('C2D2_input', 9.8, 4.85, 8.7, 1.2, 'C2D2: maximum → mean / major\nAssessment date: GSDateFinal', edge='#D5A142')
        box('Iowa_proxy', .5, 3.55, 18., .85, 'Iowa point stages; conversion flags and original codes retained')
        box('chronology', .5, 1.9, 18., 1.1,
            'Nondecreasing stages within planting sequences\nVE, V1–V9, VT, R1–R6; first source/site/year/stage date')
        box('combined_table', .5, .45, 18., .85, 'Combined observation table with an explicit source column')
        arrow('DWD_input', 'Iowa_proxy', 4.85, 4.85, 4.85, 4.4)
        arrow('C2D2_input', 'Iowa_proxy', 14.15, 4.85, 14.15, 4.4)
        arrow('Iowa_proxy', 'chronology', 9.5, 3.55, 9.5, 3.0)
        arrow('chronology', 'combined_table', 9.5, 1.9, 9.5, 1.3)
        verify()
        caption = ('Fig. 3. Stage conversion and chronological processing. '
            '(a) Retained DWD stage dates. (b) C2D2 growth stage assessments through R6: '
            'grey symbols show initial Iowa categories, the dashed line shows the nondecreasing sequence, and filled squares mark each stage’s first retained assessment. '
            '(c) Maximum-first selection, approximate Iowa conversion and earliest-date filtering. '
            'Intermediate stages can remain unobserved. Assessment dates constrain stage occupancy; source audits retain repeats and adjustments.')
        return _finish(base, 'fig3', fig, [('DWD_example', examples[0][1]), ('C2D2_example', examples[1][1]),
            ('processing_nodes', pd.DataFrame(nodes)), ('processing_edges', pd.DataFrame(edges))], caption,
            inputs=[*paths, Path(__file__)], extra=dict(examples_independent=True,
                stage_labels=_stage_order([s for _, frame in examples for column in ['stage', 'Iowa_raw'] for s in frame[column]]),
                stage_mapping_is_approximate=True, C2D2_dates_are_observation_dates=True,
                first_stage_selection_applied=True, data_preprocessing_only=True,
                example_selection='DWD: first sorted sequence with seven retained states within 180 d. C2D2: 5–15 records within 366 d, at least four states, a maximum-stage record, a chronology adjustment and recorded R6; rank by most reproductive stages, most total stages, fewest records, then sorted sequence key'))
