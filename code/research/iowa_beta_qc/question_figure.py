"""Open, native-size schematic of the question and its three empirical tests.

All glyph coordinates are diagram geometry, never fitted or observed outcomes.
The workbook retains the complete scientific mapping and the drawing geometry.
"""

from data_paths import release_directory

from data_paths import dataset_file

from pathlib import Path

import json

import matplotlib.pyplot as plt

from matplotlib.patches import Arc, Circle, FancyArrowPatch, Polygon

import numpy as np

import pandas as pd

from . import STAGES

RESEARCH_QUESTION = (
    'How does phenology model choice affect regional accuracy and climate-impact uncertainty?'
)

def figure1(base):
    """Render a unified comparison schematic, with inspectable diagram data."""
    # Local import permits figures.figure1() to delegate here without a cycle.
    from . import figures as f

    base = release_directory(base)
    meta_path = (dataset_file(base, 'manifest.json'))
    zone_path = (dataset_file(base, 'en_reference_cells.csv'))
    meta = json.loads(meta_path.read_text())
    zones = int(pd.read_csv(zone_path, usecols=['en_zone']).en_zone.nunique())
    height = 14.4
    ink, muted, pale = '#263C46', '#637B88', '#D5E0E6'
    blue, gold = f.COLORS['T'], f.COLORS['nonlinear_T']
    learned = [f.COLORS[key] for key in
               ['residual_RF', 'residual_MLP', 'thermal_transformer']]
    labels, geometry, text_artists = [], [], []

    with plt.rc_context(f.common.STYLE):
        fig = f.new_figure(height)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set(xlim=(0, 19), ylim=(0, height))
        ax.set_axis_off()

        def text(key, value, x, y, *, bold=False, color=ink, ha='center', role='label'):
            artist = ax.text(x, y, value, fontsize=12, color=color, ha=ha, va='center',
                             fontweight='bold' if bold else 'normal', linespacing=1.2)
            labels.append(dict(node=key, text=value, x_cm=x, y_cm=y,
                               scientific_role=role, font_pt=12))
            text_artists.append((key, artist))
            return artist

        def line(key, points, color=muted, width=1.0, style='-', role='schematic geometry', zorder=1):
            xy = np.asarray(points, dtype=float)
            ax.plot(xy[:, 0], xy[:, 1], color=color, linewidth=width, linestyle=style,
                    solid_capstyle='round', zorder=zorder)
            geometry.append(dict(element=key, kind='line', points_cm=json.dumps(points),
                                 color=color, line_width_pt=width, line_style=style,
                                 role=role, empirical_values=False))

        def arrow(key, p0, p1, *, color=muted, rad=0., width=1.0, role='logical relationship'):
            ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle='-|>', mutation_scale=10,
                                        linewidth=width, color=color, shrinkA=0, shrinkB=0,
                                        connectionstyle=f'arc3,rad={rad}', zorder=1))
            geometry.append(dict(element=key, kind='arrow', points_cm=json.dumps([p0, p1]),
                                 curvature=rad, color=color, role=role, empirical_values=False))

        def circle(key, x, y, radius, *, edge=muted, face='white', width=1., style='-',
                   role='schematic symbol'):
            ax.add_patch(Circle((x, y), radius, edgecolor=edge, facecolor=face,
                                linewidth=width, linestyle=style, zorder=2))
            geometry.append(dict(element=key, kind='circle', x_cm=x, y_cm=y,
                                 radius_cm=radius, color=edge, facecolor=face, role=role,
                                 empirical_values=False))

        def polygon(key, points, edge=muted, face='white', role='schematic symbol'):
            ax.add_patch(Polygon(points, closed=True, edgecolor=edge, facecolor=face,
                                 linewidth=.9, joinstyle='round', zorder=2))
            geometry.append(dict(element=key, kind='polygon', points_cm=json.dumps(points),
                                 color=edge, facecolor=face, role=role, empirical_values=False))

        # A question-led hierarchy, without enclosing boxes or facet titles.
        text('research_question',
             'How does phenology model choice affect regional accuracy\n'
             'and uncertainty in climate-impact assessment?',
             9.5, 13.65, bold=True, role='central research question')
        text('cohort', f'{meta["observations"]:,} observations · {len(STAGES)} Iowa stages · '
             f'{meta["countries"]} countries · {zones} EN zones', 9.5, 12.35,
             role='observed cohort, not model performance')

        # Distinct observation precision is visible before the shared fit.
        line('DWD_date_rule', [[.7, 11.55], [1.65, 11.55]], pale, 1.1)
        circle('DWD_onset', 1.15, 11.55, .075, edge=ink, face=ink)
        text('DWD_precision', 'DWD stage dates', 1.9, 11.55, ha='left')
        line('C2D2_interval', [[12.6, 11.55], [13.3, 11.55]], muted, 1.4)
        line('C2D2_lower', [[12.6, 11.44], [12.6, 11.66]], muted, 1.1)
        line('C2D2_upper', [[13.3, 11.44], [13.3, 11.66]], muted, 1.1)
        text('C2D2_precision', 'C2D2 growth stage\nassessments', 13.55, 11.55, ha='left')
        text('shared_fit', 'Joint calibration', 9.0, 11.55, color=muted,
             role='common calibration preserves observation-specific precision')

        # The two arms are complete model comparisons, not a claim that every
        # learned model is algebraically additive to the Beta model.
        text('thermal_models', 'Calibrated thermal models', 4.6, 10.35, bold=True)
        text('correction_models', 'Learned models', 14.0, 10.35, bold=True)
        line('thermal_arm', [[1.0, 9.62], [8.25, 9.62]], pale, 2.)
        line('correction_arm', [[10.5, 9.62], [18.0, 9.62]], pale, 2.)
        for key, value, x, color in [('linear', 'Linear', 3.3, blue),
                                     ('beta', 'Beta', 5.8, gold)]:
            circle(key + '_node', x, 9.62, .09, edge=color, face=color)
            text(key + '_name', value, x, 9.08)
        for key, value, x, color in [('RF', 'RF', 11.6, learned[0]),
                                     ('MLP', 'MLP', 14.0, learned[1]),
                                     ('Transformer', 'Transformer', 16.6, learned[2])]:
            circle(key + '_node', x, 9.62, .075, edge=color, face=color)
            text(key + '_name', value, x, 9.08)
        arrow('thermal_to_comparison', (8.35, 9.62), (9.02, 9.62), color=muted)
        arrow('correction_to_comparison', (10.35, 9.62), (9.68, 9.62), color=muted)
        circle('comparison_hub', 9.35, 9.62, .26, edge=muted)
        # A paired-symbol glyph in the hub avoids another text-heavy container.
        line('paired_left', [[9.26, 9.51], [9.26, 9.73]], blue, 1.6, zorder=3)
        line('paired_right', [[9.44, 9.51], [9.44, 9.73]], learned[0], 1.6, zorder=3)

        # Branch lines share a single hub and rejoin below: one question, three
        # complementary tests, one conditional interpretation.
        centres = [3.2, 9.5, 15.8]
        for key, x in zip(['gain', 'transfer', 'adequacy'], centres):
            arrow(key + '_branch', (9.35, 8.62), (x, 8.05),
                  rad=(.08 if x < 9 else -.08 if x > 10 else 0.), color='#9DB0BB')
        line('comparison_stem', [[9.35, 9.27], [9.35, 8.62]], '#9DB0BB')

        text('gain_question', 'Beyond thermal timing?', centres[0], 7.58, bold=True)
        text('transfer_question', 'Does the gain transfer?', centres[1], 7.58, bold=True)
        text('adequacy_question', 'What does MAE measure?', centres[2], 7.58, bold=True)

        # Clock faces identify prediction families without suggesting an error
        # magnitude, a direction of improvement, or a measured rate curve.
        for key, x in [('thermal_clock', 1.9), ('learned_clock', 4.5)]:
            circle(key, x, 6.12, .66, edge=pale, width=1.4)
            line(key + '_hand', [[x, 6.12], [x, 6.50]], ink, 1.2, zorder=3)
            line(key + '_minute', [[x, 6.12], [x + .28, 5.94]], ink, 1.2, zorder=3)
            circle(key + '_pivot', x, 6.12, .035, edge=ink, face=ink)
        for key, theta1, theta2, color in [('linear_arc', 90, 270, blue),
                                           ('beta_arc', -90, 90, gold)]:
            ax.add_patch(Arc((1.9, 6.12), 1.32, 1.32, theta1=theta1, theta2=theta2,
                             linewidth=3., color=color, zorder=3))
            geometry.append(dict(element=key, kind='clock arc', x_cm=1.9, y_cm=6.12,
                                 radius_cm=.66, angle_start_deg=theta1, angle_end_deg=theta2,
                                 color=color, role='thermal model family; no quantitative encoding',
                                 empirical_values=False))
        for index, color in enumerate(learned):
            start = index * 360/len(learned)
            ax.add_patch(Arc((4.5, 6.12), 1.32, 1.32, theta1=start, theta2=start + 360/len(learned),
                             linewidth=3., color=color, zorder=3))
            geometry.append(dict(element=f'learned_arc_{index}', kind='clock arc',
                                 x_cm=4.5, y_cm=6.12, radius_cm=.66, angle_start_deg=start,
                                 angle_end_deg=start + 360/len(learned), color=color,
                                 role='learned model family; no quantitative encoding', empirical_values=False))
        text('clock_comparison', 'vs', 3.2, 6.12, color=muted)
        text('thermal_clock_label', 'Thermal', 1.9, 5.08)
        text('learned_clock_label', 'Learned', 4.5, 5.08)
        text('gain_indicator', 'ΔMAE + signed bias (d)', centres[0], 4.22)
        text('gain_comparisons', 'Calibration within each split', centres[0], 3.59, color=muted)

        # A held-out location and its buffer, beside forward time cutoffs.
        circle('spatial_buffer', 8.00, 6.15, .63, edge=muted, style='--')
        circle('held_out_location', 8.00, 6.15, .10, edge=gold, face=gold)
        for index, (dx, dy) in enumerate([(-.92, .35), (-.83, -.43), (.88, .49), (.93, -.37)]):
            circle(f'source_location_{index}', 8.00 + dx, 6.15 + dy, .075, edge=blue, face=blue)
        arrow('later_years', (9.65, 6.15), (12.00, 6.15), color=muted)
        for key, x, label in [('cutoff_2011', 10.75, '2011')]:
            line(key, [[x, 5.97], [x, 6.33]], ink, 1.0)
            text(key + '_label', label, x, 6.77, color=muted)
        text('spatial_label', '25-km buffer', 8.0, 5.08)
        text('time_label', 'Later years', 10.9, 5.08)
        text('transfer_indicator', 'Transfer and response (d)', centres[1], 4.22)
        text('transfer_comparison', 'Holdouts · SSP scenarios', centres[1], 3.59, color=muted)

        # Stage progression and environmental domains, with no numerical error
        # marks or colours that could be mistaken for a performance map.
        def crop(key, x, y, scale):
            line(key + '_stem', [[x, y], [x, y + scale]], muted, 1.)
            for j, (side, level) in enumerate([(-1, .30), (1, .50), (-1, .69)]):
                points = [[x, y + level * scale],
                          [x + side * .30 * scale, y + (level + .17) * scale],
                          [x + side * .43 * scale, y + (level + .14) * scale],
                          [x + side * .20 * scale, y + (level - .03) * scale],
                          [x, y + level * scale]]
                polygon(key + f'_leaf_{j}', points, edge=muted, face='#E4ECE9')
        for key, x, label, scale in [('emergence', 14.05, 'VE', .45),
                                    ('tassel', 15.80, 'VT', 1.12),
                                    ('maturity', 17.55, 'R6', 1.12)]:
            crop(key, x, 6.00, scale)
            text(key + '_label', label, x, 5.60, color=muted)
        arrow('stage_progression', (14.65, 5.60), (15.20, 5.60), color=pale)
        arrow('stage_progression_later', (16.35, 5.60), (16.95, 5.60), color=pale)
        # Two occupancy intervals illustrate precision and width without empirical magnitudes.
        for key,x0,x1,y in [('narrow_interval',14.7,16.4,5.12),('wide_interval',14.3,17.3,4.78)]:
            line(key,[[x0,y],[x1,y]],muted,1.4,role='schematic stage-occupancy interval')
            for side,x in [('lower',x0),('upper',x1)]:
                line(key+'_'+side,[[x,y-.08],[x,y+.08]],muted,1.)
        line('assessment_day',[[15.8,4.62],[15.8,5.28]],gold,1.,style='--',role='schematic assessment day')
        text('adequacy_indicator', 'Position · width · duration', centres[2], 4.22)
        text('adequacy_domains', 'Timing → weather exposure', centres[2], 3.59, color=muted)

        for key, x in zip(['gain', 'transfer', 'adequacy'], centres):
            arrow(key + '_to_choice', (x, 3.04), (9.5, 2.35), color='#A8BBC6',
                  rad=(-.06 if x < 9 else .06 if x > 10 else 0.))
        text('conditional_choice', 'Conditional model choice for regional crop assessment',
             9.5, 1.76, bold=True, role='combined interpretation, not unconditional superiority')
        text('climate_scope', 'Historical validation · SSP climate scenarios',
             9.5, 1.08, color=muted, role='scope of supported inference')

        # In addition to the shared native-font/canvas checks, reject all label
        # collisions in this unified diagram before exporting the manuscript file.
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        checked_bounds = []
        for key, artist in text_artists:
            bounds = artist.get_window_extent(renderer)
            checked_bounds.append((key, bounds))
        for index, (key, bounds) in enumerate(checked_bounds):
            for other_key, other_bounds in checked_bounds[index + 1:]:
                if bounds.overlaps(other_bounds):
                    raise AssertionError(('Figure 1 text collision', key, other_key))

        mapping = pd.DataFrame([
            dict(research_question=RESEARCH_QUESTION, test='Improvement beyond calibrated thermal timing',
                 diagram_question='Beyond thermal timing?',
                 comparison='Linear versus directly calibrated Beta thermal; learned specifications versus Beta; each model fitted on the calibration samples of its validation split',
                 indicator='MAE difference and signed bias', unit='days',
                 interpretation='Separate thermal response-shape gain from added learned flexibility'),
            dict(research_question=RESEARCH_QUESTION, test='Spatial and later-period transfer',
                 diagram_question='Does the gain transfer?',
                 comparison='Grouped random validation; buffered spatial holdout; temporal holdout from 2011; paired later-period versus grouped-random predictions on matched records; SSP2-4.5 and SSP5-8.5 climate projections; diagnostic temperature-input perturbations; shared dated-record errors',
                 indicator='Paired MAE changes with 95% weather-cell confidence intervals', unit='days',
                 interpretation='Test persistence of improvement in new locations and later periods'),
            dict(research_question=RESEARCH_QUESTION, test='Meaning and use of reduced MAE',
                 diagram_question='What does MAE measure?',
                 comparison='Source-specific errors; stage-interval centre and width; dated window position and duration; observed flowering-to-milk weather exposure',
                 indicator='MAE and bias; exact interval and window contributions; exposure-count error', unit='days',
                 interpretation='Distinguish arrival accuracy, assessment compatibility and weather-exposure accuracy'),
        ])
        models = pd.DataFrame([
            dict(model=key, name=f.NAMES[key], color=f.COLORS[key], backbone=backbone,
                 diagram_clock='Thermal' if key in ['T', 'nonlinear_T'] else 'Learned')
            for key, backbone in [
                ('T', 'Directly calibrated linear thermal rate'),
                ('nonlinear_T', 'Directly calibrated Beta thermal rate'),
                ('residual_RF', 'Corrections anchored to the exact calibrated Beta baseline'),
                ('residual_MLP', 'Corrections anchored to the exact calibrated Beta baseline'),
                ('thermal_transformer', 'Independent linear-rate thermal backbone'),
            ]
        ])
        cohort = pd.DataFrame([
            dict(quantity=key, value=int(meta[key]), unit='count') for key in
            ['source_rows', 'observations', 'units', 'weather_cells', 'countries']
        ] + [dict(quantity='retained_Iowa_stages', value=len(STAGES), unit='count'),
             dict(quantity='observed_EN_zones', value=zones, unit='count')])
        precision = pd.DataFrame([
            dict(source='DWD', observations=int(meta['DWD_dates']),
                 meaning='Dated stage onset', precision='Observed onset dates'),
            dict(source='C2D2', observations=int(meta['C2D2_visits']),
                 meaning='Point Iowa stage recorded during a growth stage assessment',
                 precision='The recorded assessment date constrains simulated stage occupancy rather than identifying an arrival date'),
        ])
        caption = (
            'Fig. 1. Research question and three linked tests for regional phenology assessment. '
            'DWD stage dates constrain arrivals; C2D2 growth stage assessments constrain occupancy on their recorded date. '
            'The first test compares thermal responses and learned corrections calibrated within the same sampling splits. '
            'The second evaluates buffered spatial and later-period transfer, SSP climate responses and shared prediction errors. '
            'The third separates observation-interval and development-window effects and evaluates flowering-to-milk weather exposure. '
            'RF and MLP use beta thermal; the Transformer retains a linear thermal response. '
            'MAE and bias are in days. Historical confidence intervals resample weather cells; SSP ensemble ranges describe climate-model spread. '
            'Clocks, locations, crop silhouettes and occupancy intervals are schematic and encode no performance magnitudes.'
        )
        return f.finish(
            base, 'fig1', fig,
            [('diagram_labels', pd.DataFrame(labels)), ('diagram_geometry', pd.DataFrame(geometry)),
             ('question_test_mapping', mapping), ('model_definitions', models), ('cohort', cohort),
             ('observation_precision', precision),
             ('retained_stages', pd.DataFrame(dict(stage=list(STAGES), stage_index=range(len(STAGES)))))],
            caption,
            [meta_path, zone_path, base / 'experiment_design.json', Path(__file__)],
            research_question=RESEARCH_QUESTION,
            workflow_type='Common evidence → paired model comparison → three tests → conditional model use',
            diagram_schematic=True, result_numbers_in_diagram=False,
            all_diagram_text_collision_checked=True, shared_controls_support_all_tests=True,
            grouped_random_role='Reference only for matched paired later-period contrasts',
            climate_scope='Historical observed-weather hindcasts, SSP climate projections and diagnostic temperature-input perturbations',
        )

if __name__ == '__main__':
    from .data import BASE
    print(json.dumps(figure1(BASE)))
