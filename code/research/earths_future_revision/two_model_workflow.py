"""Study overview with observed geography and explicitly schematic design glyphs."""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch, Polygon, Rectangle
from matplotlib.path import Path as DrawingPath
import numpy as np
import pandas as pd
import shapefile

from plotting import common
from .nature_reference_style import COLORS, NAMES, HEADERS, INK, NAVY as OUTLINE, OCEAN


TEAL = '#487A56'
TRAIN = '#AFC9D8'
TEST = '#324E69'
HOT = '#D4732C'


def _text(ax, x, y, value, *, bold=False, ha='left', va='center'):
    return ax.text(x, y, value, color=INK, ha=ha, va=va,
        weight='bold' if bold else 'normal', linespacing=1.18)


def _arrow(ax, start, end, *, lw=1.5):
    ax.annotate('', xy=end, xytext=start,
        arrowprops=dict(arrowstyle='-|>', color=INK, lw=lw,
            shrinkA=0, shrinkB=0, mutation_scale=13))


def _panel(ax, y, letter, title, header):
    ax.add_patch(Rectangle((.4, y - .42), 18.2, .84,
        facecolor=header, edgecolor='none'))
    _text(ax, .85, y, letter, ha='center', bold=True)
    _text(ax, 1.40, y, title, bold=True)


def _plant(ax, x, y, height, leaves, *, ear, mature):
    """Vector maize silhouette: conceptual development, not a measured trajectory."""
    color = '#A58A42' if mature else TEAL
    ax.plot([x, x], [y, y + height], color=color, lw=1.6,
        solid_capstyle='round')
    for i in range(leaves):
        fraction = .2 + .65 * i / max(leaves - 1, 1)
        side = -1 if i % 2 else 1
        reach = height * (.55 - .21 * fraction)
        yy = y + fraction * height
        vertices = [(x, yy), (x + side * reach * .4, yy + .23 * height),
            (x + side * reach, yy + .18 * height),
            (x + side * reach * 1.1, yy + .10 * height),
            (x + side * reach * .45, yy + .15 * height),
            (x, yy), (x, yy)]
        codes = [DrawingPath.MOVETO, *([DrawingPath.CURVE4] * 6)]
        ax.add_patch(PathPatch(DrawingPath(vertices, codes),
            facecolor=color, edgecolor=color, lw=.4))
    tip = y + height
    for offset in [-.17, 0, .17]:
        ax.plot([x, x + offset], [tip - .05, tip + .2 - abs(offset) * .4],
            color=color, lw=1)
    if ear:
        cob = [(x + .02, y + height * .44), (x + .14, y + height * .76),
            (x + .22, y + height * .79), (x + .26, y + height * .7),
            (x + .14, y + height * .44)]
        ax.add_patch(Polygon(cob, facecolor='#E9BC5E', edgecolor=color, lw=.6))


def _window_example(ax):
    """Schematic time series. Each strip encodes time overlap, not degree-days."""
    tmax = np.array([25, 28, 33, 34, 29, 26, 32, 35, 33, 28, 32, 27])
    threshold = 30
    x0, width = 3.15, .48
    centers = x0 + width * (np.arange(len(tmax)) + .5)
    y0 = 4.16
    y = y0 + .132 * (tmax - threshold)
    _text(ax, 2.83, y0, '30 °C', ha='right')
    for day in range(len(tmax) + 1):
        x = x0 + day * width
        ax.plot([x, x], [2.02, 4.98], color='#E0E6E9', lw=.5, zorder=0)
    ax.plot([x0, x0 + len(tmax) * width], [y0, y0],
        color=INK, lw=.9, linestyle=(0, (4, 3)))
    ax.plot(centers, y, color=INK, lw=1)
    ax.scatter(centers, y, s=25, c=np.where(tmax >= threshold, HOT, 'white'),
        edgecolors=INK, linewidth=.65, zorder=3)
    for label, row, start, end in [('Recorded', 3.0, 1.7, 8.4), ('Predicted', 2.25, 4.2, 10.4)]:
        _text(ax, 2.83, row, label, ha='right')
        for day, daily_max in enumerate(tmax):
            lo, hi = max(day, start), min(day + 1, end)
            if hi > lo:
                ax.add_patch(Rectangle((x0 + lo * width, row - .20), (hi - lo) * width, .40,
                    facecolor=HOT if daily_max >= threshold else '#D1DDE2',
                    edgecolor='white', lw=.65))
        ax.add_patch(Rectangle((x0 + start * width, row - .20), (end - start) * width, .40,
            facecolor='none', edgecolor=INK, lw=.65))
    ax.add_patch(Rectangle((2.22, 1.37), .32, .32, facecolor=HOT, lw=0))
    _text(ax, 2.72, 1.53, 'Hot-day overlap')


def _grid_glyph(ax, x, y, *, spatial=False):
    for row in range(3):
        for col in range(7):
            held = (col >= 5) if spatial else (row * 7 + col) in [1, 5, 10, 13, 16]
            color = 'white' if spatial and col == 4 else (TEST if held else TRAIN)
            ax.add_patch(Rectangle((x + col * .41, y + row * .32), .33, .25,
                facecolor=color, edgecolor='#637886' if color == 'white' else 'none', lw=.6))


def build_workflow(*, root, export, canvas):
    height = 20.2
    site_path = root / 'data/phen_ob/site.csv'
    manifest_path = root / 'data/phen_ob/iowa_beta_qc_20261029/manifest.json'
    sites = pd.read_csv(site_path)[['site_id', 'lat', 'lon']]
    manifest = json.loads(manifest_path.read_text())
    stage_groups = [('Flowering proxy', 7.4), ('Milk', 11.8), ('Maturity', 16.2)]
    family_keys = ['T', 'linear_MLP']
    model_labels = [NAMES[family] for family in family_keys]
    sections = [
        ('a', 'European observations and weather',
            'Observation locations, harmonized phenology outputs and shared daily temperature'),
        ('b', 'Residual correction of a fixed linear thermal model',
            'A learned correction changes the predicted flowering proxy and milk dates and the window duration'),
        ('c', 'Validation of phenology and heat exposure',
            'All three designs evaluate phenology. Only spatial and later-year tests evaluate heat exposure.'),
        ('d', 'Heat exposure from the flowering proxy to the milk stage',
            'The position and length of each developmental window determine its overlap with hot days'),
    ]
    with plt.rc_context(common.STYLE):
        fig = canvas(height)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set(xlim=(0, 19), ylim=(0, height))
        ax.axis('off')
        for (letter, title, _), y, header in zip(sections, [19.46, 15.06, 11.50, 6.70], HEADERS):
            _panel(ax, y, letter, title, header)

        # The geographic marks are actual observation locations, pooled in one style.
        map_ax = fig.add_axes([.85 / 19, 16.57 / height, 4.45 / 19, 2.25 / height])
        map_ax.set(xlim=(-12, 36), ylim=(35, 61), aspect=1/np.cos(np.deg2rad(50)))
        map_ax.axis('off')
        map_ax.add_patch(Rectangle((-12,35),48,26,facecolor=OCEAN,edgecolor='none'))
        with shapefile.Reader(str(common.BASEMAP)) as reader:
            for shape in reader.shapes():
                if shape.bbox[2] < -12 or shape.bbox[0] > 36 or shape.bbox[3] < 35 or shape.bbox[1] > 61:
                    continue
                points = np.asarray(shape.points)
                for start, stop in zip(shape.parts, [*shape.parts[1:], len(points)]):
                    map_ax.add_patch(Polygon(points[start:stop], closed=True,
                        facecolor='white', edgecolor='#85949E', lw=.25))
        map_ax.scatter(sites.lon, sites.lat, s=1.15, c=TEAL, alpha=.75, lw=0, rasterized=True)
        _text(ax, 3.07, 16.02, f'{len(sites):,} locations', ha='center')
        _text(ax, 11.8, 18.57,
            f'{manifest["observations"]:,} observations in {manifest["countries"]} countries',
            bold=True, ha='center')
        for label, x in stage_groups:
            _plant(ax, x, 16.99, 1.00, 7, ear=label != 'Flowering proxy', mature=label == 'Maturity')
            _text(ax, x, 16.62, label, ha='center')
        for x in [8.52, 12.92]:
            _arrow(ax, (x,17.52), (x + 2.15,17.52), lw=1.)
        _text(ax, 11.8, 16.02, '17 harmonized outputs · daily temperature', ha='center')

        # The corrected model adds learned date residuals to the same frozen base.
        _text(ax, 7.0, 14.13, 'Flowering proxy date', ha='center', bold=True)
        _text(ax, 15.25, 14.13, 'Milk date', ha='center', bold=True)
        for family,label,left,right,y in zip(family_keys,model_labels,
                [6.3,7.7],[14.2,16.3],[13.36,12.55]):
            color=COLORS[family]
            _text(ax,1.10,y,label)
            ax.plot([left,right],[y,y],color=color,lw=4,solid_capstyle='butt',alpha=.58)
            ax.scatter([left],[y],s=50,c=color,zorder=3,marker='o')
            ax.scatter([right],[y],s=50,c=color,zorder=3,marker='s')
        for left,right in [(6.3,7.7),(14.2,16.3)]:
            ax.plot([left,right],[13.36,12.55],color='#526D7D',lw=.9,ls=(0,(2,2)),zorder=1)

        # Deliberately schematic memberships; no invented split sizes or scores.
        _grid_glyph(ax, 2.0, 9.72)
        _grid_glyph(ax, 8.10, 9.72, spatial=True)
        x0 = 14.10
        for i in range(7):
            ax.add_patch(Rectangle((x0 + i * .42, 9.74), .34, .4,
                facecolor=TRAIN if i < 4 else TEST, edgecolor='none'))
        ax.plot([15.74,15.74],[9.65,10.21],color=OUTLINE,lw=.95)
        _text(ax, 15.74, 10.53, '2011', ha='center')
        for x,title,scope in [(3.4,'Grouped random','Phenology only'),
                (9.5,'Buffered spatial','Phenology and exposure'),
                (15.6,'Later years','Phenology and exposure')]:
            _text(ax, x, 9.18, title, ha='center', bold=True)
            _text(ax, x, 8.56, scope, ha='center')
        for x,color,label in [(4.25,TRAIN,'Calibration'),(8.65,TEST,'Test'),(11.60,'white','25 km buffer')]:
            ax.add_patch(Rectangle((x,7.56),.32,.27,facecolor=color,
                edgecolor='#637886' if color=='white' else 'none',lw=.6))
            _text(ax, x+.48, 7.695, label)

        ax.plot([9.5,9.5],[1.28,5.91],color='#C5CFD6',lw=.8)
        _text(ax, 4.95, 5.68, 'Historical validation', ha='center', bold=True)
        _text(ax, 14.05, 5.68, 'Climate projections', ha='center', bold=True)
        _window_example(ax)
        _text(ax, 14.05, 4.67, '1995–2014', ha='center')
        for x,label in [(12.10,'SSP2–4.5'),(16.0,'SSP5–8.5')]:
            _arrow(ax,(14.05,4.29),(x,3.51),lw=1)
            _text(ax,x,3.06,label,ha='center',bold=True)
        _text(ax,14.05,2.31,'2041–2060',ha='center')
        _text(ax,14.05,1.53,'Five GCMs · fixed sowing',ha='center')
        _text(ax,9.5,.59,'Daily Tmax ≥30 °C · sensitivity tests at 25 and 35 °C',ha='center')
        caption = (
            'Fig. 1. Study design for residual learning and heat-exposure evaluation. '
            f'(a) The pooled cohort contains {manifest["observations"]:,} European maize phenology records with '
            'daily temperature inputs. Points mark observation locations. Harmonized outputs span VE, V1–V9, '
            'VT and R1–R6 and retain the native criteria described in Section 2.2. '
            '(b) The MLP corrects stage dates from the fixed linear thermal model (Section 2.4). '
            'Circles and squares mark the flowering proxy and milk stage, respectively. '
            '(c) All three designs evaluate phenology. Only the buffered spatial and later-year tests evaluate '
            'heat exposure. (d) Orange dots mark days with Tmax ≥30 °C. Orange segments show the fraction '
            'of each hot day within each window. Recorded windows use dated events or stage-assessment visits, '
            'which indicate stage occupancy. Projections use five GCMs and two SSPs on common ERA5-Land cells '
            'with fixed sowing. Plants, windows, split memberships and daily temperatures are schematic.')
        tables = [
            ('workflow', pd.DataFrame(sections, columns=['panel', 'title', 'description'])),
            ('study_counts', pd.DataFrame([
                ('observations', manifest['observations']), ('countries', manifest['countries']),
                ('observation_locations', len(sites)), ('harmonized_outputs', 17)],
                columns=['quantity', 'count'])),
            ('map_locations', sites),
            ('models', pd.DataFrame({'family': family_keys,
                'display_label': [x.replace('\n', ' ') for x in model_labels],
                'color': [COLORS[x] for x in family_keys]})),
            ('validation', pd.DataFrame([
                ('grouped_random', 'Held-out weather-cell planting years and connected trial groups'),
                ('buffered_spatial', 'Held-out 50-km blocks; 25-km calibration buffer'),
                ('later_years', '2011 onward held out'),
                ('recorded_windows', 'Flowering-proxy-to-milk windows bounded by retained dates of events or stage-assessment visits')],
                columns=['design', 'description'])),
            ('application_design', pd.DataFrame([
                ('historical_window', 'Recorded and simulated flowering-proxy-to-milk dates'),
                ('temperature_thresholds_C', '25; 30; 35'),
                ('GCM_count', '5'), ('SSPs', 'SSP2-4.5; SSP5-8.5'),
                ('baseline', '1995–2014'), ('future', '2041–2060'),
                ('conditions', 'Fixed sowing, common ERA5-Land cells, reported endpoint availability')],
                columns=['quantity', 'definition'])),
            ('diagram_notes', pd.DataFrame([
                ('map', 'Actual shared observation coordinates, pooled across providers'),
                ('plants', 'Schematic morphology; no measured stage trajectory'),
                ('model_windows', 'Schematic predicted dates and durations for both models'),
                ('validation_glyphs', 'Schematic memberships; counts are not split proportions'),
                ('temperature_trace', 'Schematic daily maximum temperature and overlap of hot days with each window')],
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
            schematic_elements=['plant silhouettes', 'model windows',
                'split memberships', 'temperature trace'],
            geographic_points='Actual observation locations; identical symbol for every provider')
