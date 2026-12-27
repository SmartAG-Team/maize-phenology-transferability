"""Study overview with observed geography and explicitly schematic design glyphs."""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, PathPatch, Polygon, Rectangle
from matplotlib.path import Path as DrawingPath
import numpy as np
import pandas as pd
import shapefile

from plotting import common


INK = '#243D4A'
MUTED = '#58717E'
TEAL = '#257D83'
TRAIN = '#B6C9D5'
TEST = '#D9854E'
PALE = '#F4F7F9'


def _text(ax, x, y, value, *, bold=False, color=INK, ha='left', va='center'):
    return ax.text(x, y, value, color=color, ha=ha, va=va,
        weight='bold' if bold else 'normal', linespacing=1.18)


def _arrow(ax, start, end, *, color=MUTED, lw=1.2):
    ax.annotate('', xy=end, xytext=start,
        arrowprops=dict(arrowstyle='-|>', color=color, lw=lw,
            shrinkA=0, shrinkB=0, mutation_scale=11))


def _panel(ax, y, height, title):
    ax.add_patch(FancyBboxPatch((.4, y), 18.2, height,
        boxstyle='round,pad=0.015,rounding_size=0.14',
        facecolor=PALE, edgecolor='#D9E3E8', lw=.7))
    _text(ax, .75, y + height - .43, title, bold=True)


def _plant(ax, x, y, height, leaves, *, reproductive=False, mature=False):
    """Vector maize silhouette: conceptual development, not a measured trajectory."""
    color = '#A58A42' if mature else TEAL
    ax.plot([x, x], [y, y + height], color=color, lw=1.6,
        solid_capstyle='round')
    for i in range(leaves):
        fraction = .2 + .65 * i / max(leaves - 1, 1)
        side = -1 if i % 2 else 1
        reach = height * (.38 - .13 * fraction)
        yy = y + fraction * height
        vertices = [(x, yy), (x + side * reach * .4, yy + .23 * height),
            (x + side * reach, yy + .18 * height),
            (x + side * reach * 1.1, yy + .10 * height),
            (x + side * reach * .45, yy + .15 * height),
            (x, yy), (x, yy)]
        codes = [DrawingPath.MOVETO, *([DrawingPath.CURVE4] * 6)]
        ax.add_patch(PathPatch(DrawingPath(vertices, codes),
            facecolor=color, edgecolor=color, lw=.4))
    if reproductive:
        tip = y + height
        for offset in [-.17, 0, .17]:
            ax.plot([x, x + offset], [tip - .05, tip + .2 - abs(offset) * .4],
                color=color, lw=1)
        cob = [(x + .02, y + height * .50), (x + .12, y + height * .73),
            (x + .20, y + height * .71), (x + .12, y + height * .48)]
        ax.add_patch(Polygon(cob, facecolor='#D6AC55', edgecolor=color, lw=.6))


def _thermal_glyph(ax, x, y, color, *, beta=False):
    ax.plot([x - .8, x - .8, x + .8], [y + .8, y, y], color='#AABBC5', lw=.8)
    u = np.linspace(0, 1, 80)
    response = np.sin(np.pi * u) ** .8 if beta else .1 + .8 * u
    ax.plot(x - .72 + 1.44 * u, y + .08 + .68 * response, color=color, lw=2.2)


def _tree_glyph(ax, x, y, color):
    nodes = [(0, .77), (-.48, .4), (.48, .4),
        (-.75, .06), (-.22, .06), (.22, .06), (.75, .06)]
    for start, end in [(0, 1), (0, 2), (1, 3), (1, 4), (2, 5), (2, 6)]:
        a, b = nodes[start], nodes[end]
        ax.plot([x + a[0], x + b[0]], [y + a[1], y + b[1]], color=color, lw=1.2)
    ax.scatter([x + a for a, _ in nodes], [y + b for _, b in nodes],
        s=17, c=color, edgecolors='white', linewidths=.5, zorder=3)


def _network_glyph(ax, x, y, color):
    layers = [[(x - .7, y + v) for v in [.05, .4, .75]],
        [(x, y + v) for v in [.05, .4, .75]],
        [(x + .7, y + .4)]]
    for left, right in zip(layers, layers[1:]):
        for a in left:
            for b in right:
                ax.plot([a[0], b[0]], [a[1], b[1]], color=color, alpha=.45, lw=.8)
    for layer in layers:
        ax.scatter(*zip(*layer), s=24, color=color, edgecolors='white',
            linewidths=.6, zorder=3)


def _sequence_glyph(ax, x, y, color):
    for i in range(5):
        xx = x - .85 + .36 * i
        ax.add_patch(Rectangle((xx, y), .24, .2, facecolor=color, alpha=.55 + .1 * (i % 3), lw=0))
        ax.plot([xx + .12, xx + .12], [y + .23, y + .45], color=color, lw=.8)
    ax.add_patch(FancyBboxPatch((x - .85, y + .45), 1.7, .34,
        boxstyle='round,pad=0,rounding_size=.08', facecolor='white', edgecolor=color, lw=1.2))
    for a, b in [(-.63, .09), (-.27, .45), (.09, -.63), (.45, -.27)]:
        ax.plot([x + a, x + b], [y + .5, y + .74], color=color, alpha=.65, lw=.8)


def _grid_glyph(ax, x, y, *, spatial=False):
    for row in range(3):
        for col in range(7):
            held = (col >= 5) if spatial else (row * 7 + col) in [1, 5, 10, 13, 16]
            color = 'white' if spatial and col == 4 else (TEST if held else TRAIN)
            ax.add_patch(Rectangle((x + col * .41, y + row * .32), .33, .25,
                facecolor=color, edgecolor='#C9D6DD' if color == 'white' else 'none', lw=.6))
    if spatial:
        ax.plot([x + 1.79, x + 1.79], [y - .08, y + .95],
            color=MUTED, lw=.8, linestyle=(0, (2, 2)))


def build_workflow(*, root, export, canvas):
    height = 20.2
    site_path = root / 'data/phen_ob/site.csv'
    manifest_path = root / 'data/phen_ob/iowa_beta_qc_20261029/manifest.json'
    sites = pd.read_csv(site_path)[['site_id', 'lat', 'lon']]
    manifest = json.loads(manifest_path.read_text())
    stage_groups = [('Flowering', 7.4), ('Milk', 11.4), ('Maturity', 15.4)]
    model_labels = ['Linear\nthermal', 'Beta\nthermal', 'RF\ncorrection',
        'MLP\ncorrection', 'Transformer']
    family_keys = ['T', 'nonlinear_T', 'residual_RF', 'residual_MLP', 'thermal_transformer']
    sections = [
        ('a', 'European observations and weather',
            'Observation locations, harmonized phenology outputs and shared daily temperature'),
        ('b', 'Predict stage timing and duration',
            'Contrasting structures predict different flowering and milk dates and window durations'),
        ('c', 'Evaluate timing accuracy and transfer',
            'Grouped random, buffered spatial and later-year evaluation; additional sensitivity controls'),
        ('d', 'Stage timing and duration determine heat exposure',
            'Uncertain stage dates change exposure-window position and duration in historical and future climates'),
    ]
    with plt.rc_context(common.STYLE):
        fig = canvas(height)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set(xlim=(0, 19), ylim=(0, height))
        ax.axis('off')
        _panel(ax, 15.65, 4.15, '(a) European observations and weather')
        _panel(ax, 11.85, 3.30, '(b) Predict stage timing and duration')
        _panel(ax, 7.20, 4.15, '(c) Evaluate timing accuracy and transfer')
        _panel(ax, .40, 6.30, '(d) Stage timing and duration determine heat exposure')
        for top, bottom in [(15.57, 15.23), (11.77, 11.43), (7.12, 6.78)]:
            _arrow(ax, (9.5, top), (9.5, bottom))

        # The geographic marks are actual observation locations, pooled in one style.
        map_ax = fig.add_axes([.85 / 19, 16.40 / height, 4.45 / 19, 2.55 / height])
        map_ax.set(xlim=(-12, 36), ylim=(35, 61), aspect=1.45)
        map_ax.axis('off')
        with shapefile.Reader(str(common.BASEMAP)) as reader:
            for shape in reader.shapes():
                if shape.bbox[2] < -12 or shape.bbox[0] > 36 or shape.bbox[3] < 35 or shape.bbox[1] > 61:
                    continue
                points = np.asarray(shape.points)
                for start, stop in zip(shape.parts, [*shape.parts[1:], len(points)]):
                    map_ax.add_patch(Polygon(points[start:stop], closed=True,
                        facecolor='#E2E9ED', edgecolor='white', lw=.35))
        map_ax.scatter(sites.lon, sites.lat, s=1.15, c=TEAL, alpha=.65, lw=0, rasterized=True)
        _text(ax, 3.0, 16.02, f'{len(sites):,} locations', ha='center')
        _text(ax, 5.8, 18.78,
            f'{manifest["observations"]:,} observations · {manifest["countries"]} countries', bold=True)
        for (label, x), plant_height, leaves, reproductive, mature in zip(stage_groups,
                [1.05, 1.05, 1.0], [7, 7, 7], [True, True, True], [False, False, True]):
            _plant(ax, x, 17.12, plant_height, leaves,
                reproductive=reproductive, mature=mature)
            _text(ax, x, 16.76, label, ha='center')
        _arrow(ax, (6.25, 16.38), (17.75, 16.38), color=TEAL, lw=1)
        _text(ax, 11.9, 16.02, '17 outputs · daily temperature', ha='center')

        # The uncertainty is in stage boundaries and duration, rather than a model leaderboard.
        _text(ax, 4.1, 14.10, 'Flowering date', ha='center', bold=True)
        _text(ax, 14.8, 14.10, 'Milk date', ha='center', bold=True)
        for left, right, y, color in [(3.7,14.1,13.65,'#759EAF'),
                (4.1,14.8,13.24,TEAL),(4.7,15.9,12.83,TEST)]:
            ax.plot([left,right],[y,y],color=color,lw=4,solid_capstyle='butt')
            ax.scatter([left,right],[y,y],s=21,c=color,zorder=3)
        ax.annotate('',xy=(14.8,12.50),xytext=(4.1,12.50),
            arrowprops=dict(arrowstyle='<->',color=MUTED,lw=1))
        _text(ax, 9.45, 12.15, 'Duration', ha='center', color=MUTED)

        # Deliberately schematic memberships; no invented split sizes or scores.
        _grid_glyph(ax, 2.0, 9.50)
        _grid_glyph(ax, 8.02, 9.50, spatial=True)
        x0 = 14.10
        for i in range(7):
            ax.add_patch(Rectangle((x0 + i * .42, 9.71), .34, .4,
                facecolor=TRAIN if i < 4 else TEST, edgecolor='none'))
        ax.plot([15.70, 15.70], [9.48, 10.33], color=MUTED, lw=.9)
        _text(ax, 15.7, 10.57, '2011', ha='center', color=MUTED)
        for x, title in [(3.4, 'Grouped random'),
                (9.5, 'Buffered spatial'),(15.6, 'Later years')]:
            _text(ax, x, 9.10, title, ha='center', bold=True)
        for x, color, label in [(5.0, TRAIN, 'Calibration'), (9.2, TEST, 'Test')]:
            ax.add_patch(Rectangle((x, 8.14), .25, .22, facecolor=color, lw=0))
            _text(ax, x + .38, 8.25, label, color=MUTED)
        ax.add_patch(Rectangle((12.0, 8.14), .25, .22,
            facecolor='white', edgecolor='#C9D6DD', lw=.6))
        _text(ax, 12.38, 8.25, '25 km buffer', color=MUTED)
        _text(ax, 9.5, 7.47,
            'Warm-season test', ha='center', color=MUTED)

        ax.plot([9.5, 9.5], [1.55, 5.72], color='#D9E3E8', lw=.8)
        _text(ax, 4.95, 5.66, 'Historical exposure', ha='center', bold=True)
        _text(ax, 14.05, 5.66, 'Future climate', ha='center', bold=True)
        # Schematic daily temperature and developmental window, labeled in the caption.
        xx = np.linspace(1.3, 8.65, 180)
        yy = 4.04 + .40 * np.sin((xx - 1.5) * .85) + .20 * np.sin(xx * 3.5)
        threshold = 4.30
        ax.add_patch(Rectangle((2.5, 3.55), 4.5, 1.5,
            facecolor='#E3EEEE', edgecolor='none'))
        ax.plot([1.3, 8.65], [threshold, threshold], color=TEST, lw=1, linestyle=(0, (4, 3)))
        ax.plot(xx, yy, color=MUTED, lw=1.5)
        ax.fill_between(xx, threshold, yy,
            where=(yy > threshold) & (xx >= 2.5) & (xx <= 7.0),
            interpolate=True, color=TEST, alpha=.6)
        _text(ax, 4.95, 5.07, '25 / 30 / 35 °C', ha='center', color=MUTED)
        ax.plot([2.5, 2.5, 7.0, 7.0], [3.45, 3.32, 3.32, 3.45], color=TEAL, lw=1.2)
        _text(ax, 4.75, 3.02, 'Recorded', ha='center', color=TEAL)
        ax.plot([3.15, 3.15, 7.45, 7.45], [2.85, 2.72, 2.72, 2.85], color=TEST, lw=1.2)
        _text(ax, 5.30, 2.42, 'Predicted', ha='center', color=TEST)
        _text(ax, 4.95, 1.86, 'Flowering → milk', ha='center')

        _text(ax, 14.05, 5.07, '5 GCMs', ha='center', color=MUTED)
        for y, label, color in [(4.35, 'SSP2-4.5', '#759EAF'),
                (3.72, 'SSP5-8.5', TEST)]:
            _text(ax, 10.10, y, label)
            for i in range(5):
                ax.add_patch(FancyBboxPatch((13.30 + i * .78, y - .18), .55, .36,
                    boxstyle='round,pad=0,rounding_size=.055',
                    facecolor=color, edgecolor='white', lw=.6))
        _text(ax, 14.05, 2.99, '1995–2014 → 2041–2060', ha='center', color=TEAL)
        _text(ax, 14.05, 2.15, 'Stage dates · heat exposure', ha='center')
        _text(ax, 9.5, .93,
            'Timing + duration → heat exposure', ha='center', color=MUTED)

        caption = (
            'Fig. 1. Study design for evaluating uncertainty in developmental timing and heat exposure. '
            '(a) European phenology observations and daily temperature inputs; all observation locations '
            'are shown with the same symbol. Seventeen harmonized outputs span VE, V1–V9, VT and R1–R6; '
            'the labels retain the biological qualifications described in Section 2.2. '
            '(b) Contrasting model structures produce different flowering and milk dates, changing both '
            'window timing and duration. The five structures and shared calibration design are detailed in Fig. 3. '
            '(c) Grouped random, buffered spatial and later-year tests evaluate transferability, '
            'complemented by warm-weather holdouts and calibration sensitivities. '
            '(d) Errors in key-stage dates shift the position and duration of developmental windows, '
            'changing the weather attributed to them. Recorded and simulated flowering-to-milk windows '
            'support historical heat-exposure validation. Climate applications compare 2041–2060 with '
            '1995–2014 using five GCMs and '
            'two SSPs under fixed management, with common-location support and endpoint availability '
            'reported explicitly. Plant silhouettes, model glyphs, split memberships and the temperature '
            'trace are schematic; only the geographic points represent observed locations.')
        tables = [
            ('workflow', pd.DataFrame(sections, columns=['panel', 'title', 'description'])),
            ('study_counts', pd.DataFrame([
                ('observations', manifest['observations']), ('countries', manifest['countries']),
                ('observation_locations', len(sites)), ('harmonized_outputs', 17)],
                columns=['quantity', 'count'])),
            ('map_locations', sites),
            ('models', pd.DataFrame({'family': family_keys,
                'display_label': [x.replace('\n', ' ') for x in model_labels],
                'color': [common.MODEL_COLORS[x] for x in family_keys]})),
            ('validation', pd.DataFrame([
                ('grouped_random', 'Held-out weather-cell planting years and connected trial groups'),
                ('buffered_spatial', 'Held-out 50-km blocks; 25-km calibration buffer'),
                ('later_years', '2011 onward held out'),
                ('warm_weather', 'Additional refitted warm-weather holdout')],
                columns=['design', 'description'])),
            ('application_design', pd.DataFrame([
                ('historical_window', 'Recorded and simulated flowering-to-milk dates'),
                ('temperature_thresholds_C', '25; 30; 35'),
                ('GCM_count', '5'), ('SSPs', 'SSP2-4.5; SSP5-8.5'),
                ('baseline', '1995–2014'), ('future', '2041–2060'),
                ('conditions', 'Fixed management, common locations, reported endpoint availability')],
                columns=['quantity', 'definition'])),
            ('diagram_notes', pd.DataFrame([
                ('map', 'Actual shared observation coordinates, pooled across providers'),
                ('plants', 'Schematic morphology; no measured stage trajectory'),
                ('model_glyphs', 'Schematic structures; no fitted response curves or scores'),
                ('validation_glyphs', 'Schematic memberships; counts are not split proportions'),
                ('temperature_trace', 'Schematic daily temperature, threshold and developmental window')],
                columns=['element', 'interpretation'])),
        ]
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        labels = [(text.get_text(), text.get_window_extent(renderer))
            for text in ax.texts if text.get_visible() and text.get_text()]
        for i, (label, bounds) in enumerate(labels):
            for other, other_bounds in labels[i + 1:]:
                if bounds.overlaps(other_bounds):
                    raise AssertionError(('fig1', 'text collision', label, other))
        return export('fig1', fig, tables, caption,
            [site_path, manifest_path, common.BASEMAP,
                common.BASEMAP.with_suffix('.shx'), common.BASEMAP.with_suffix('.dbf'),
                __file__],
            panels=4, observation_sources_pooled_in_display=True,
            all_diagram_text_collision_checked=True,
            schematic_elements=['plant silhouettes', 'model structures',
                'split memberships', 'temperature trace'],
            geographic_points='Actual observation locations; identical symbol for every provider')
