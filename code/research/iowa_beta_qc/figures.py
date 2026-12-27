"""Native-size study figures and their inspectable numerical plotting data."""

from data_paths import release_directory

from data_paths import dataset_file

from pathlib import Path

import matplotlib.pyplot as plt

from matplotlib.patches import Polygon, Patch

import numpy as np

import pandas as pd

import shapefile

from . import STAGES, VERSION

from .data import BASE, ROOT

from simulation.calibration import FAMILIES

from .error_figures import MAP_BOUNDARY_NOTE

from plotting import common as common

from plotting.diagrams import _diagram

NAMES = dict(zip(FAMILIES, ['Linear thermal', 'Beta thermal', 'RF', 'MLP', 'Transformer']))

COLORS = common.MODEL_COLORS

PCOLORS = ['#0072B2', '#D55E00', '#009E73', '#CC79A7']

def finish(base, stem, fig, tables, caption, inputs=(), **extra):
    from matplotlib.text import Text
    from .terminology import paper_language
    for artist in fig.findobj(Text):
        if artist.get_text(): artist.set_text(paper_language(artist.get_text()))
    return common._finish(base, stem, fig, tables, paper_language(caption), inputs=[*inputs, Path(__file__), Path(__file__).with_name('terminology.py')],
        extra=dict(study_version=VERSION, stage_labels=list(STAGES),
            model_display_names=NAMES, **extra))

def new_figure(height):
    return plt.figure(figsize=(19 / 2.54, height / 2.54), dpi=300)

def axis(fig, x, y, w, h, height, letter):
    return common._axis(fig, x, y, w, h, height, letter)

def figure1(base):
    from .question_figure import figure1 as draw_question
    return draw_question(base)

def figure4(base):
    base = release_directory(base)
    mapping = (dataset_file(BASE, 'en_reference_cells.csv'))
    cells = pd.read_csv(mapping, keep_default_na=False)
    cells['x_m'], cells['y_m'] = common.TO_MAP.transform(cells.weather_longitude, cells.weather_latitude)
    lower = cells[['x_m','y_m']].min().to_numpy() - 130000
    upper = cells[['x_m','y_m']].max().to_numpy() + 130000
    h, w = 10.8, 12
    mh = w * (upper[1]-lower[1]) / (upper[0]-lower[0])
    definitions = [
        ('ALN','Alpine North','#DCDCDC'),('BOR','Boreal','#2D6A4F'),
        ('NEM','Nemoral','#CC79A7'),('ATN','Atlantic North','#56B4E9'),
        ('ALS','Alpine South','#999999'),('CON','Continental','#0072B2'),
        ('ATC','Atlantic Central','#009E73'),('PAN','Pannonian','#E69F00'),
        ('LUS','Lusitanian','#D55E00'),('ANA','Anatolian','#3A0CA3'),
        ('MDM','Med. mountains','#6D597A'),('MDN','Med. North','#B8A150'),('MDS','Med. South','#8A5A44')]
    definitions = [row for row in definitions if row[0] in set(cells.en_zone)]
    zones,names,palette = map(list,zip(*definitions))
    labels = pd.read_csv((dataset_file(release_directory(base), 'labels.csv.gz')),usecols=['source','weather_cell','unit'])
    coverage = labels.merge(cells[['weather_cell','en_zone','en_zone_status']],on='weather_cell',validate='many_to_one')
    coverage = coverage.groupby(['source','en_zone','en_zone_status']).agg(
        observations=('unit','size'),weather_cells=('weather_cell','nunique'),planting_sequences=('unit','nunique')).reset_index()
    with plt.rc_context(common.STYLE):
        fig = new_figure(h)
        ax = axis(fig,.4,.5,w,mh,h,None)
        ax.set(xlim=(lower[0],upper[0]),ylim=(lower[1],upper[1]),aspect='equal',xticks=[],yticks=[])
        ax.set_facecolor('#F5F8FA')
        with shapefile.Reader(str(common.BASEMAP)) as reader:
            for record in reader.iterShapeRecords():
                xy=np.asarray(record.shape.points)
                starts=list(record.shape.parts)+[len(xy)]
                for start,end in zip(starts[:-1],starts[1:]):
                    ring=xy[start:end]
                    if len(ring)<3 or ring[:,0].max() < -15 or ring[:,0].min()>35 or ring[:,1].max()<32 or ring[:,1].min()>64:
                        continue
                    x,y=common.TO_MAP.transform(ring[:,0],ring[:,1])
                    ax.add_patch(Polygon(np.c_[x,y],facecolor='white',edgecolor='#9AA6AD',linewidth=.4))
        for zone,color in zip(zones,palette):
            q=cells[cells.en_zone.eq(zone)]
            ax.scatter(q.x_m,q.y_m,color=color,marker='s',s=10,edgecolors='white',linewidths=.1)
        fig.legend([Patch(facecolor=color) for color in palette],[f'{z}: {n}' for z,n in zip(zones,names)],
            loc='center left',bbox_to_anchor=(12.6/19,5.3/h),frameon=False,handlelength=.7,handletextpad=.4,labelspacing=.6)
        sx,sy=common.TO_MAP.transform(4,37)
        ax.plot([sx,sx+500000],[sy,sy],color='#273941',linewidth=1.2)
        ax.text(sx+250000,sy+50000,'500 km',ha='center',va='bottom')
        caption=('Fig. 4. European Environmental Zones (EnZ; EnS v8; Metzger, 2018) represented by qualified weather cells. '
            f'Colours identify the {cells.en_zone.nunique()} observed zones among the thirteen published zones. All {len(cells):,} cells are assigned; uncovered cells use the nearest polygon. '
            'Med.: Mediterranean. Projection: ETRS89-LAEA Europe. Basemap: Natural Earth 1:50m. ' + MAP_BOUNDARY_NOTE)
        columns=[c for c in cells if c.startswith('en_') or c.startswith('weather_') or c in ['x_m','y_m']]
        return finish(base,'fig4',fig,[('environmental_zone_cells',cells[columns]),
            ('zone_legend',pd.DataFrame(dict(en_zone=zones,name=names,color=palette))),
            ('zone_support',coverage)],caption,[mapping,(dataset_file(base, 'labels.csv.gz'))],
            primary_environmental_grouping='Published European Environmental Zones only')

def figure5(base):
    h = 19.4
    questions = dict(response='How does response shape affect stage timing across environments?', correction='Trees or neural corrections, given the same baseline and inputs?', sequence='Can weather-history-dependent rates reproduce held-out stage timing?')
    roles = [('T', '(a)', 'response', 'Piecewise linear thermal reference', 'No learned correction', 'Daily mean temperature; fixed 8/30/44 °C cardinals'), ('nonlinear_T', '(a)', 'response', 'Nonlinear beta response shape', 'Independent calibrated thermal model', 'Daily mean temperature; fixed cardinals; source-selected beta curvature'), ('residual_RF', '(b)', 'correction', 'Conditional tree-based date correction', 'Exact final calibrated beta baseline', 'Beta dates/gaps; weather summaries; sowing season; initial daylength; reference MAT/DTR; stage'), ('residual_MLP', '(b)', 'correction', 'Conditional neural date correction', 'Exact same final calibrated beta baseline as RF', 'Same predictors as RF'), ('thermal_transformer', '(c)', 'sequence', 'Causal sequence-dependent rate adjustment', 'Linear triangular thermal rate', 'Weekly past-only temperature/daylength prefixes; no static sowing-season or reference-climate predictors')]
    roles = pd.DataFrame(roles, columns=['family', 'panel', 'comparison', 'scientific_role', 'baseline', 'inputs'])
    roles['display_name'] = roles.family.map(NAMES)
    roles['comparison_question'] = roles.comparison.map(questions)
    input_groups = ['daily_mean_temperature', 'sowing_as_day_zero', 'sowing_season', 'static_initial_daylength', 'stage_identity_and_beta_dates', 'weather_summaries_to_beta_stage', 'weekly_causal_weather_prefixes', 'reference_MAT_DTR', 'calibrated_beta_schedule', 'residual_MLP_schedule']
    direct = {'T': {'daily_mean_temperature', 'sowing_as_day_zero'}, 'nonlinear_T': {'daily_mean_temperature', 'sowing_as_day_zero'}, 'residual_RF': {'daily_mean_temperature', 'sowing_as_day_zero', 'sowing_season', 'static_initial_daylength', 'stage_identity_and_beta_dates', 'weather_summaries_to_beta_stage', 'reference_MAT_DTR', 'calibrated_beta_schedule'}, 'residual_MLP': {'daily_mean_temperature', 'sowing_as_day_zero', 'sowing_season', 'static_initial_daylength', 'stage_identity_and_beta_dates', 'weather_summaries_to_beta_stage', 'reference_MAT_DTR', 'calibrated_beta_schedule'}, 'thermal_transformer': {'daily_mean_temperature', 'sowing_as_day_zero', 'weekly_causal_weather_prefixes'}}
    matrix = pd.DataFrame([dict(family=family, display_name=NAMES[family], input_group=group, usage='direct' if group in direct[family] else 'absent') for family in FAMILIES for group in input_groups])
    details = dict(daily_mean_temperature='Mean of daily Tmin and Tmax (°C); thermal rate or prefix summaries', sowing_as_day_zero='Recorded sowing anchors elapsed days for every family; not a static seasonal predictor', sowing_season='Static sine and cosine of recorded sowing day of year', static_initial_daylength='Static daylength on sowing day (h); Transformer instead receives daylength through weather prefixes', stage_identity_and_beta_dates='Requested stage index, beta arrival day, previous arrival and phase duration; not observed target stages', weather_summaries_to_beta_stage='Means and standard deviations of Tmin, Tmax, daylength and mean temperature over prefixes and 7/30-day windows; accumulated beta thermal rate', weekly_causal_weather_prefixes='Past-only weekly temperature/daylength features, elapsed-day position and causal attention; no static context vector', reference_MAT_DTR='Continuous 1981–2010 MAT and DTR (°C); historical site-level climate descriptors', calibrated_beta_schedule='Same final calibrated beta artifact is the RF and MLP inference baseline; excluded-group teachers provide training features', residual_MLP_schedule='MLP component stage arrivals (days after sowing)')
    matrix['input_definition'] = matrix.input_group.map(details)
    matrix['panel'] = matrix.family.map(roles.set_index('family').panel)
    roles['panel'] = [f'({chr(97 + i)})' for i in range(len(roles))]
    matrix['panel'] = matrix.family.map(roles.set_index('family').panel)
    from .model_structure_figure import draw
    with plt.rc_context(common.STYLE):
        fig, nodes, edges = draw(FAMILIES, NAMES, COLORS)
        caption = 'Fig. 5. Phenological model structures. Five models return seventeen ordered Iowa stage dates.'
        return finish(base, 'fig5', fig, [('nodes', pd.DataFrame(nodes)), ('edges', pd.DataFrame(edges)), ('model_roles', roles), ('input_matrix', matrix)], caption, [ROOT / 'model/linear_thermal/model.py', ROOT / 'model/beta_thermal/model.py', ROOT / 'model/random_forest/model.py', ROOT / 'model/mlp/model.py', ROOT / 'model/transformer/model.py', ROOT / 'simulation/calibration.py', Path(__file__).with_name('model_structure_figure.py')], diagram_schematic=True, panels=5, all_diagram_text_collision_checked=True, residual_baseline='Same calibrated beta artifact for RF and MLP', transformer_backbone='Linear triangular; causal weather prefixes; no static climate/sowing-season inputs', representative_models=True, architecture_comparison_is_causal=False)
