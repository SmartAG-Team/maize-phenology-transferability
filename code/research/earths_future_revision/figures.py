"""Native-size figures for source definitions and climate-impact sensitivity."""

from __future__ import annotations

import json
from pathlib import Path
import textwrap

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from matplotlib.patches import Polygon, Patch
import shapefile
import numpy as np
import pandas as pd

from plotting import common

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / 'data/simulation_results/earths_future_revision_20261101'
PUBLICATION = EVIDENCE / 'publication'
FAMILIES = ['T', 'nonlinear_T', 'residual_RF', 'residual_MLP', 'thermal_transformer']
NAMES = dict(zip(FAMILIES, ['Linear thermal', 'Beta thermal', 'RF', 'MLP', 'Transformer']))
COLORS = common.MODEL_COLORS


def canvas(height):
    return plt.figure(figsize=(19 / 2.54, height / 2.54), dpi=300)


def axis(fig, box, height, letter):
    return common._axis(fig, *box, height, letter)


def clean(ax, grid='y'):
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis=grid, color='#E1E7EB', linewidth=.6)


def export(stem, fig, tables, caption, inputs=(), **extra):
    PUBLICATION.mkdir(parents=True, exist_ok=True)
    if (EVIDENCE/'timing_exposure/verification.json').exists():
        from .timing_exposure_publication import MAIN_FIGURES,renumber_references
        stem=MAIN_FIGURES.get(stem,stem)
        caption=renumber_references(caption)
    if (EVIDENCE/'timing_exposure/window_prediction_scores.csv').exists():
        from .result_organization import FIGURES,rewrite
        stem=FIGURES.get(stem,stem);caption=rewrite(caption)
    return common._finish(PUBLICATION, stem, fig, tables, caption,
        inputs=[*inputs, Path(__file__)], extra=dict(
            revision='earths_future_revision_20261101',
            stage_labels='Harmonized output labels; native definitions remain source specific',
            **extra))


def workflow():
    from .workflow_figure import build_workflow
    return build_workflow(root=ROOT, export=export, canvas=canvas)


def target_sensitivity():
    folder = EVIDENCE / 'observations'
    scores = pd.read_csv(folder / 'scores.csv')
    contrasts = pd.read_csv(folder / 'paired_contrasts.csv')
    cohort_names = dict(native_dated_events='Native dated\nevents',
        assessment_compatibility='Stage\nassessments', morphology_anchors='Morphology\nanchors',
        dated_kernel_anchors='Dated kernel\nanchors',
        standard_codes_no_promotion='Standard\ncodes only')
    cohorts = list(cohort_names)
    q = contrasts[contrasts.family.eq('residual_MLP') & contrasts.metric.eq('mae_days')
        & contrasts.cohort.isin(cohorts)].copy()
    height = 12.5
    plotted = []
    with plt.rc_context(common.STYLE):
        fig = canvas(height)
        for letter, protocol, bottom in [('a', 'spatial', 7.35), ('b', 'temporal_2011', 2.05)]:
            ax = axis(fig, (2.15, bottom, 16.25, 3.6), height, letter)
            one = q[q.protocol.eq(protocol)].set_index('cohort').loc[cohorts].reset_index()
            color = '#0072B2' if protocol == 'spatial' else '#D55E00'
            ax.axhline(0, color='#667781', lw=.9)
            x = np.arange(len(one))
            ax.errorbar(x, one.value, yerr=np.vstack([one.value-one.low, one.high-one.value]),
                fmt='o', color=color, capsize=3, lw=1.3)
            ax.set(xticks=x, xticklabels=[cohort_names[c] for c in cohorts],
                ylabel='MLP − beta MAE (d)')
            ax.tick_params(axis='x', length=0)
            clean(ax)
            plotted.append(one.assign(panel=f'({letter})'))
        caption = ('Fig. S13. Robustness to native observation definitions. (a) Buffered spatial and (b) later-year '
            'validation compare MLP-minus-original-beta MAE on identical records within each target subset. '
            'Morphology anchors retain documented correspondences at BBCH 09, 59, 71, 73, 75 and 87; dated kernel '
            'anchors are native DWD milk and maturity events. They do not establish identical population thresholds '
            'or exact Iowa-stage timing. Whiskers are paired 95% whole-weather-cell bootstrap intervals '
            '(2,000 resamples). Subsets overlap and have different developmental support; estimates are post-fit '
            'target restrictions, not independent recalibrations.')
        return export('figs13', fig, [('plotted_contrasts', pd.concat(plotted)),
            ('all_scores', scores), ('cohort_support', pd.read_csv(folder/'cohort_support.csv')),
            ('native_criteria', pd.read_csv(folder/'native_criteria_counts.csv'))], caption,
            [folder/'scores.csv', folder/'paired_contrasts.csv', folder/'summary.json'])


def native_exposure():
    folder = EVIDENCE / 'observations'
    scores = pd.read_csv(folder / 'native_exposure_scores.csv')
    summary = json.loads((folder / 'summary.json').read_text())
    cohorts = {row['protocol']: row for row in summary['native_exposure_cohorts']}
    spatial, temporal = cohorts['spatial'], cohorts['temporal_2011']
    height = 12.2
    plotted = []
    with plt.rc_context(common.STYLE):
        fig = canvas(height)
        for letter, metric, bottom, ylabel in [
            ('a','mae_days',7.15,'Exposure MAE (d)'),
            ('b','bias_days',1.8,'Exposure bias (d)')]:
            ax = axis(fig, (2.15, bottom, 16.25, 3.5), height, letter)
            for k, (protocol, marker, offset) in enumerate([
                ('spatial','o',-.12), ('temporal_2011','s',.12)]):
                one = scores[scores.protocol.eq(protocol) & scores.threshold_c.eq(30)
                    & scores.metric.eq(metric)].set_index('family').loc[FAMILIES].reset_index()
                for i, row in one.iterrows():
                    ax.errorbar(i+offset, row.value,
                        yerr=[[row.value-row.low],[row.high-row.value]], fmt=marker,
                        mfc=COLORS[row.family] if k == 0 else 'white', color=COLORS[row.family], capsize=3)
                plotted.append(one.assign(panel=f'({letter})'))
            ax.set(xticks=range(5), xticklabels=[NAMES[f].replace(' thermal','\nthermal') for f in FAMILIES], ylabel=ylabel)
            ax.tick_params(axis='x', length=0)
            if metric == 'bias_days': ax.axhline(0,color='#667781',lw=.9)
            clean(ax)
        fig.legend(handles=[Line2D([],[],marker='o',color='#435762',lw=0,label='Spatial'),
            Line2D([],[],marker='s',mfc='white',color='#435762',lw=0,label='Temporal')],
            loc='upper center', bbox_to_anchor=(.55,.995), ncol=2, frameon=False)
        caption = ('Fig. S12. Heat-exposure validation using pooled DWD and C2D2 recorded dates. '
            '(a) MAE and (b) signed bias of days with daily Tmax ≥30 °C between recorded flowering '
            '(R1) and milk-stage (R3) dates. Both sources receive identical date treatment. Model windows '
            'use the corresponding harmonized outputs and the same daily weather. '
            f'Spatial validation contains {spatial["common"]:,} matched planting sequences across '
            f'{len(spatial["common_countries"])} countries; temporal validation contains {temporal["common"]:,} sequences. '
            'Whiskers are 95% whole-weather-cell bootstrap intervals (2,000 resamples). Positive bias '
            'denotes excess simulated exposure. Exposure indicators do not estimate crop injury. '
            'Threshold sensitivities at 25 and 35 °C accompany the numerical data.')
        return export('figs12', fig, [('plotted_scores', pd.concat(plotted)),
            ('all_thresholds', scores), ('paired_contrasts', pd.read_csv(folder/'native_exposure_paired.csv'))],
            caption, [folder/'native_exposure_scores.csv', folder/'native_exposure_paired.csv',folder/'summary.json'])


def harmonized_stage_errors():
    path = ROOT/'data/simulation_results/iowa_beta_qc_20261029/analysis/day_stages.csv'
    data = pd.read_csv(path)
    q = data[data.protocol.eq('spatial') & data.metric.eq('mae_days') & data.family.isin(FAMILIES)].copy()
    order = q[['stage','stage_index']].drop_duplicates().sort_values('stage_index').stage.tolist()
    values = q.pivot(index='stage',columns='family',values='value').loc[order,FAMILIES]
    height = 14
    with plt.rc_context(common.STYLE):
        fig = canvas(height)
        ax = axis(fig,(2.0,1.5,14.8,11.3),height,'a')
        image = ax.imshow(values.to_numpy(), aspect='auto', cmap='YlOrRd', vmin=0,vmax=20)
        ax.set(yticks=range(len(order)),yticklabels=order,xticks=range(5),
            xticklabels=[NAMES[f].replace(' thermal','\nthermal') for f in FAMILIES], ylabel='Harmonized output')
        ax.tick_params(axis='both',length=0)
        for i, row in enumerate(values.to_numpy()):
            for j,value in enumerate(row):
                ax.text(j,i,f'{value:.1f}',ha='center',va='center',color='white' if value>=12 else '#253C47')
        bar = fig.colorbar(image,cax=fig.add_axes([17.1/19,1.5/height,.3/19,11.3/height]),extend='max')
        bar.set_label('Temporal MAE (d)');bar.set_ticks([0,5,10,15,20])
        caption = ('Fig. S9. Temporal errors across harmonized outputs. (a) Spatial-test MAE in days for the '
            'original five models; numbers use identical finite records within each output. Iowa labels identify '
            'harmonized output categories and do not establish exact biological equivalence of native source events. '
            'Dated events use arrival errors, whereas assessments use distance to the simulated occupancy interval. '
            'Source definitions and support are given in Tables S1–S2; native-event and morphology-anchor '
            'sensitivities appear in Fig. S13. The colourbar arrow denotes values above 20 d.')
        return export('figs9',fig,[('plotted_stage_errors',q)],caption,[path])


def build_observation_figures():
    return [workflow(), target_sensitivity(), native_exposure(), harmonized_stage_errors()]


def projection_support():
    folder = EVIDENCE/'climate'
    sites = pd.read_csv(folder/'timing_site_support.csv')
    parts = pd.read_csv(folder/'timing_factorial_components.csv')
    coverage = sites.groupby('en_zone').agg(sites=('weather_cell','size'),
        five=('complete_all_five','sum'),four=('complete_without_linear','sum')).reset_index()
    coverage['five_fraction'] = coverage.five/coverage.sites
    coverage['four_fraction'] = coverage.four/coverage.sites
    coverage = coverage.sort_values('five_fraction')
    x,y = common.TO_MAP.transform(sites.longitude.to_numpy(),sites.latitude.to_numpy())
    sites['x_m'],sites['y_m'] = x,y
    sites['retention_class'] = np.where(sites.complete_all_five,'All five',
        np.where(sites.complete_without_linear,'Recovered without linear','Still incomplete'))
    height = 18.6
    plotted=[]
    with plt.rc_context(common.STYLE):
        fig=canvas(height)
        ax=axis(fig,(.7,10.7,8.0,6.5),height,'a')
        ax.set(xlim=(x.min()-150000,x.max()+150000),ylim=(y.min()-150000,y.max()+150000),
            aspect='equal',xticks=[],yticks=[],facecolor='#F2F6F8')
        with shapefile.Reader(str(common.BASEMAP)) as reader:
            for shape in reader.shapes():
                points=np.asarray(shape.points);starts=list(shape.parts)+[len(points)]
                for a,b in zip(starts[:-1],starts[1:]):
                    ring=points[a:b]
                    if len(ring)<3 or ring[:,0].max() < -15 or ring[:,0].min()>36 or ring[:,1].max()<30 or ring[:,1].min()>65:continue
                    rx,ry=common.TO_MAP.transform(ring[:,0],ring[:,1])
                    ax.add_patch(Polygon(np.c_[rx,ry],facecolor='white',edgecolor='#B5C0C7',lw=.35))
        retention_colors={'All five':'#0072B2','Recovered without linear':'#E69F00','Still incomplete':'#7E858B'}
        for label,color in retention_colors.items():
            q=sites[sites.retention_class.eq(label)]
            ax.scatter(q.x_m,q.y_m,s=5,c=color,linewidths=0,label=label,zorder=3)
        sx,sy=common.TO_MAP.transform(2,36.5)
        ax.plot([sx,sx+500000],[sy,sy],color='#253E4B',lw=1.2)
        ax.text(sx+250000,sy+70000,'500 km',ha='center',va='bottom')
        ax.legend(loc='upper center',bbox_to_anchor=(.5,-.025),frameon=False,
            handletextpad=.3,borderaxespad=0,labelspacing=.3)
        ax=axis(fig,(10.7,10.7,7.7,6.5),height,'b')
        yy=np.arange(len(coverage))
        ax.barh(yy-.16,coverage.five_fraction*100,height=.28,color='#0072B2',label='All five')
        ax.barh(yy+.16,coverage.four_fraction*100,height=.28,color='#E69F00',label='Without linear')
        ax.set(yticks=yy,yticklabels=coverage.en_zone,xlim=(0,102),xticks=[0,50,100],xlabel='Complete locations (%)')
        clean(ax,'x')
        components=[('phenology_share','Phenology','#E69F00'),('gcm_share','GCM','#0072B2'),('interaction_share','Interaction','#7E858B')]
        for letter,metric,left in [('c','R6_date_change',1.7),('d','VT_R6_duration_change',11.0)]:
            ax=axis(fig,(left,2.0,7.2,5.6),height,letter)
            q=parts[parts.scenario.eq('ssp585')&parts.en_zone.eq('all')&parts.metric.eq(metric)
                &parts.ensemble.isin(['all_five','without_linear'])].set_index('ensemble').loc[['all_five','without_linear']].reset_index()
            bottom=np.zeros(2)
            for column,label,color in components:
                values=q[column].to_numpy()*100
                ax.bar([0,1],values,bottom=bottom,color=color,width=.55)
                for xx,lo,value in zip([0,1],bottom,values):
                    if value>=8:ax.text(xx,lo+value/2,f'{value:.0f}%',ha='center',va='center',color='white' if column=='gcm_share' else '#172F3D')
                bottom+=values
            ax.set(xticks=[0,1],xticklabels=['All five','Without\nlinear'],ylim=(0,100),yticks=[0,50,100],ylabel='Finite-ensemble SS (%)')
            ax.tick_params(axis='x',length=0);clean(ax)
            plotted.append(q.assign(panel=f'({letter})'))
        fig.legend(handles=[Patch(facecolor=c,label=l) for _,l,c in components],
            loc='lower center',bbox_to_anchor=(.54,.005),ncol=3,frameon=False,columnspacing=1.0)
        caption=('Fig. 9. Geographic support and ensemble composition in projected phenology. '
            '(a) Complete VT and maturity predictions across all periods, years and GCMs at 4,285 weather-cell locations. '
            'Blue locations satisfy all five original models; gold locations are recovered when linear thermal is omitted; '
            'grey locations remain incomplete. (b) Complete-location fractions by environmental zone: '
            'blue bars use all five models; gold bars use all four models without linear and include '
            'the blue locations, unlike the additional-location map class in (a). '
            '(c) Maturity-date change and (d) VT-proxy-to-maturity duration change under SSP5-8.5: crossed sums of squares '
            '(SS) attributable to phenology-model choice, GCM choice and their interaction. Both decompositions use the '
            'same 2,722 locations, separating ensemble composition from changing geographic support. Shares describe '
            'the tested finite ensemble, not probabilities or total projection uncertainty. Map: ETRS89-LAEA, '
            'Natural Earth 1:50m. Blue locations also satisfy the four-model completeness condition.')
        return export('fig9',fig,[('retention_map',sites),('zone_retention',coverage),
            ('plotted_factorial',pd.concat(plotted)),('all_factorial_components',parts),
            ('support_sensitivity',pd.read_csv(folder/'timing_support_sensitivity.csv'))],caption,
            [folder/'timing_site_support.csv',folder/'timing_factorial_components.csv',folder/'timing_support_sensitivity.csv'],
            geographic_scale_bar=True,projection='EPSG:3035',factorial_support='same 2722 locations')


def projected_heat():
    folder=EVIDENCE/'climate'
    means=pd.read_csv(folder/'heat_ensemble_responses.csv')
    gcms=pd.read_csv(folder/'heat_gcm_responses.csv')
    robustness=pd.read_csv(folder/'heat_regional_robustness.csv')
    cohort='four_model_heat_complete';families=FAMILIES[1:]
    selected=means[means.cohort.eq(cohort)&means.threshold_c.eq(30)&means.family.isin(families)]
    points=gcms[gcms.cohort.eq(cohort)&gcms.threshold_c.eq(30)&gcms.family.isin(families)]
    zones=['ATN','NEM','ALS','CON','ATC','LUS','MDM','PAN','MDN','MDS']
    matrix=selected[selected.scenario.eq('ssp585')&selected.en_zone.ne('all')].pivot(
        index='en_zone',columns='family',values='future_exposure_d').loc[zones,families]
    ranks=robustness[robustness.cohort.eq(cohort)&robustness.threshold_c.eq(30)].copy()
    height=20.6
    with plt.rc_context(common.STYLE):
        fig=canvas(height)
        ax=axis(fig,(2.1,15.35,16.1,3.8),height,'a')
        for i,family in enumerate(families):
            for scenario,offset,marker in [('ssp245',-.16,'o'),('ssp585',.16,'s')]:
                row=selected[selected.en_zone.eq('all')&selected.family.eq(family)&selected.scenario.eq(scenario)].iloc[0]
                g=points[points.en_zone.eq('all')&points.family.eq(family)&points.scenario.eq(scenario)].sort_values('gcm')
                xx=i+offset
                ax.plot([xx,xx],[row.change_gcm_min_d,row.change_gcm_max_d],color=COLORS[family],lw=1)
                for j,value in enumerate(g.change_d):
                    ax.plot(xx+np.linspace(-.055,.055,5)[j],value,marker=marker,ms=4,
                        color=COLORS[family],mfc=COLORS[family] if scenario=='ssp245' else 'white',lw=0)
                ax.plot([xx-.09,xx+.09],[row.change_d,row.change_d],color='#263D48',lw=2)
        ax.axhline(0,color='#72818A',lw=.8)
        ax.set(xticks=range(4),xticklabels=[NAMES[f].replace(' thermal','\nthermal') for f in families],
            ylabel='Exposure change (d)')
        ax.tick_params(axis='x',length=0);clean(ax)
        fig.legend(handles=[Line2D([],[],marker='o',lw=0,color='#435762',label='SSP2-4.5'),
            Line2D([],[],marker='s',lw=0,mfc='white',color='#435762',label='SSP5-8.5')],
            loc='upper center',bbox_to_anchor=(.55,.995),ncol=2,frameon=False)
        ax=axis(fig,(2.1,6.25,14.75,6.4),height,'b')
        vmax=float(np.ceil(matrix.to_numpy().max()/5)*5)
        image=ax.imshow(matrix.to_numpy(),aspect='auto',cmap='YlOrRd',vmin=0,vmax=vmax)
        ax.set(yticks=range(10),yticklabels=zones,xticks=range(4),
            xticklabels=[NAMES[f].replace(' thermal','\nthermal') for f in families])
        ax.tick_params(axis='both',length=0)
        for i,row in enumerate(matrix.to_numpy()):
            for j,value in enumerate(row):ax.text(j,i,f'{value:.1f}',ha='center',va='center',color='white' if value>vmax*.58 else '#253E4B')
        bar=fig.colorbar(image,cax=fig.add_axes([17.25/19,6.25/height,.3/19,6.4/height]))
        bar.set_label('Future heat exposure (d)')
        ax=axis(fig,(2.1,1.35,16.1,2.6),height,'c')
        for scenario,offset,color in [('ssp245',-.17,'#0072B2'),('ssp585',.17,'#D55E00')]:
            q=ranks[ranks.scenario.eq(scenario)].set_index('en_zone').loc[zones]
            ax.bar(np.arange(10)+offset,q.highest_exposure_increase_count,width=.3,color=color)
        ax.set(xticks=range(10),xticklabels=zones,ylim=(0,20),yticks=[0,10,20],ylabel='Largest-increase\ncount (of 20)')
        ax.tick_params(axis='x',length=0);clean(ax)
        caption=('Fig. 10. Projected flowering-proxy-to-milk heat exposure. '
            '(a) Change in days with daily Tmax ≥30 °C from 1995–2014 to 2041–2060 for four models on the '
            'same 4,279 locations. Symbols are individual GCMs, black marks are their means and vertical lines '
            'are their ranges, not confidence intervals. Circles denote SSP2-4.5; open squares denote SSP5-8.5. '
            '(b) Future absolute exposure under SSP5-8.5 by environmental zone, averaged equally over locations '
            'and GCMs. (c) Number of model–GCM combinations identifying each zone as having the largest exposure '
            'increase; blue bars denote SSP2-4.5 and vermilion bars SSP5-8.5. Absolute hotspots and largest increases '
            'are different estimands. Windows use harmonized flowering-proxy and milk outputs with fractional '
            'daily overlap; they do not establish female-silking exposure, crop injury or adaptation benefits. '
            'Sowing dates, fitted parameters and historical reference-climate predictors remain fixed.')
        return export('fig10',fig,[('plotted_ensemble',selected),('individual_GCMs',points),
            ('regional_robustness',ranks),('all_threshold_sensitivity',means)],caption,
            [folder/'heat_ensemble_responses.csv',folder/'heat_gcm_responses.csv',folder/'heat_regional_robustness.csv'])


def calibration_controls():
    folder=EVIDENCE/'calibration'
    selected=pd.read_csv(folder/'selected_candidates.csv')
    scores=pd.read_csv(folder/'spatial_primary_matched_scores.csv')
    q=selected[selected.model.str.startswith('beta_expanded')].copy()
    models=['frozen_linear','calendar_1280','beta_expanded_320','beta_expanded_1280','frozen_beta','frozen_MLP']
    labels=['Original\nlinear','Calendar\n1,280','Expanded\nbeta\n320','Expanded\nbeta\n1,280','Original\nbeta','Original\nMLP']
    test=scores[scores.source.eq('all')&scores.metric.eq('mae_d')&scores.model.isin(models)].set_index('model').loc[models].reset_index()
    height=13.2
    with plt.rc_context(common.STYLE):
        fig=canvas(height)
        ax=axis(fig,(3.1,8.25,15.25,3.5),height,'a')
        for budget,offset,marker,color in [(320,-.045,'o','#0072B2'),(1280,.045,'s','#D55E00')]:
            one=q[q.budget.eq(budget)].sort_values('case')
            ax.plot(np.arange(1,6)+offset,one.curvature,marker=marker,color=color,lw=1.2,label=f'{budget:,} updates')
        ax.set_yscale('log',base=2)
        ax.set(xticks=range(1,6),xlabel='Spatial fold',ylabel='Selected curvature κ',ylim=(.025,.28),yticks=[.03125,.0625,.125,.25])
        ax.set_yticklabels(['0.03125','0.0625','0.125','0.25']);clean(ax)
        ax.legend(loc='upper right',frameon=False,ncol=2)
        ax=axis(fig,(2.0,2.0,16.35,3.9),height,'b')
        colorlist=['#0072B2','#777777','#A1701A','#D55E00','#E69F00','#CC79A7']
        for i,row in test.iterrows():
            ax.errorbar(i,row.value,yerr=[[row.value-row.low],[row.high-row.value]],fmt='o',color=colorlist[i],capsize=3)
        ax.set(xticks=range(len(models)),xticklabels=labels,ylabel='Matched temporal MAE (d)')
        ax.tick_params(axis='x',length=0);clean(ax)
        caption=('Fig. S10. Calibration range, optimization budget and calendar-duration controls. '
            '(a) Beta curvature selected independently in each preserved spatial split from eight candidates '
            '(0.03125–4), comparing maximum budgets of 320 and 1,280 updates. Selection first minimizes unavailable '
            'tuning predictions and then the hierarchically weighted mixed objective; selected candidates are '
            'interior to the expanded grid. (b) Independent spatial-test MAE on the same 218,728 records used by '
            'the original five-model comparison. The calendar comparator jointly calibrates 17 ordered elapsed-day '
            'thresholds without temperature input. Whiskers are 95% whole-weather-cell bootstrap intervals '
            '(2,000 resamples). Additional optimization improves neither equal-record MAE nor evidence for a '
            'physiological optimum. All original fitted models remain unchanged.')
        return export('figs10',fig,[('selected_curvatures',q),('matched_MAE',test),
            ('all_source_scores',scores),('all_inner_candidates',pd.read_csv(folder/'curvature_inner_history.csv'))],
            caption,[folder/'selected_candidates.csv',folder/'spatial_primary_matched_scores.csv',folder/'summary.json'])


def warm_holdout():
    folder=EVIDENCE/'calibration/warm_weather'
    scores=pd.read_csv(folder/'direct_warm/scores.csv')
    models=['T','calendar','nonlinear_T','residual_MLP']
    labels=['Linear thermal','Calendar','Beta thermal','MLP']
    q=scores[scores.source.eq('all')&scores.metric.eq('mae_d')].set_index('model').loc[models].reset_index()
    contrasts=scores[scores.model.eq('residual_MLP')&scores.metric.eq('mae_minus_beta_d')].set_index('source').loc[['all','DWD','C2D2']].reset_index()
    height=12.8
    with plt.rc_context(common.STYLE):
        fig=canvas(height)
        ax=axis(fig,(2.1,7.7,16.1,3.5),height,'a')
        for i,row in q.iterrows():
            color=COLORS.get(row.model,'#777777')
            ax.errorbar(i,row.value,yerr=[[row.value-row.low],[row.high-row.value]],fmt='o',color=color,capsize=3)
        ax.set(xticks=range(4),xticklabels=labels,ylabel='Warm-holdout MAE (d)')
        ax.tick_params(axis='x',length=0);clean(ax)
        ax=axis(fig,(2.1,1.9,16.1,3.7),height,'b')
        ax.axhline(0,color='#6D7B84',lw=.9)
        for i,row in contrasts.iterrows():
            ax.errorbar(i,row.value,yerr=[[row.value-row.low],[row.high-row.value]],fmt='o',color='#CC79A7',capsize=3)
        ax.set(xticks=range(3),xticklabels=['All records','Native dated\nevents','Stage\nassessments'],ylabel='MLP − beta MAE (d)')
        ax.tick_params(axis='x',length=0);clean(ax)
        caption=('Fig. S11. Independent warm-weather domain holdout. '
            '(a) MAE on 16,742 records from directly warm planting sequences and (b) paired MLP-minus-beta MAE '
            'contrasts by observation operator. Directly warm sequences have first-120-day mean air temperature '
            '≥19 °C. All connected weather-cell/year/trial groups containing such sequences are excluded from '
            'calibration, normalization and nested teacher fits; independent tuning uses only cooler-source groups. '
            'Source support ends below 19 °C and direct targets begin above it. All four models have complete '
            'predictions in this test. Whiskers are 95% whole-weather-cell bootstrap intervals (2,000 resamples). '
            'This observed-weather hindcast tests transfer to warm seasons and does not establish future '
            'counterfactual accuracy or geographical independence across all years.')
        return export('figs11',fig,[('overall_MAE',q),('paired_operator_contrasts',contrasts),
            ('all_scores',scores)],caption,[folder/'direct_warm/scores.csv',folder/'protocol_before_fit.json',folder/'complete.json'])


def beta_projection_sensitivity():
    folder=EVIDENCE/'climate/expanded_beta'
    timing=pd.read_csv(folder/'timing_responses.csv')
    heat=pd.read_csv(folder/'heat_responses.csv')
    variants=['beta_original','beta_expanded_320','beta_expanded_1280']
    labels=['Original beta','Expanded beta\n320 updates','Expanded beta\n1,280 updates']
    height=17.8;plotted=[]
    with plt.rc_context(common.STYLE):
        fig=canvas(height)
        for letter,metric,bottom,ylabel in [('a','R6_date_change',12.7,'Maturity-date change (d)'),
            ('b','VT_R6_duration_change',7.25,'VT-proxy–maturity\nduration change (d)'),
            ('c','heat',1.8,'Heat-exposure change (d)')]:
            ax=axis(fig,(2.5,bottom,15.8,3.5),height,letter)
            data=heat[heat.threshold_c.eq(30)] if metric=='heat' else timing[timing.metric.eq(metric)]
            value='change_d' if metric=='heat' else 'mean_change_d'
            for scenario,offset,marker,color in [('ssp245',-.10,'o','#0072B2'),('ssp585',.10,'s','#D55E00')]:
                q=data[data.scenario.eq(scenario)&data.cohort.eq('competitive_four')&data.en_zone.eq('all')].set_index('variant').loc[variants].reset_index()
                for i,row in q.iterrows():
                    ax.errorbar(i+offset,row[value],yerr=[[row[value]-row.gcm_min_d],[row.gcm_max_d-row[value]]],
                        fmt=marker,color=color,capsize=3,mfc=color if scenario=='ssp245' else 'white')
                plotted.append(q.assign(panel=f'({letter})'))
            ax.axhline(0,color='#70808A',lw=.8)
            ax.set(xticks=range(3),xticklabels=labels,ylabel=ylabel)
            ax.tick_params(axis='x',length=0);clean(ax)
        fig.legend(handles=[Line2D([],[],marker='o',lw=0,color='#0072B2',label='SSP2-4.5'),
            Line2D([],[],marker='s',lw=0,mfc='white',color='#D55E00',label='SSP5-8.5')],
            loc='upper center',bbox_to_anchor=(.55,.995),ncol=2,frameon=False)
        caption=('Fig. S14. Climate-response sensitivity to the expanded beta calibration. '
            '(a) Maturity-date change and (b) VT-proxy-to-maturity duration change on the identical 4,161 locations '
            'retained by the original four-model cohort. (c) Change in flowering-proxy-to-milk exposure to '
            'Tmax ≥30 °C on the identical 4,279 heat-complete locations. All changes compare 2041–2060 with '
            '1995–2014. Points are equal-location and five-GCM means; whiskers are GCM ranges, not confidence '
            'intervals. Expanded variants use calibration-only curvature selection with budgets of 320 or '
            '1,280 updates. Their historical matched MAE is higher than that of the original beta model '
            '(Fig. S10); the additional variants represent calibration sensitivity rather than an improved '
            'model or independent ensemble members. Fixed management and reference-climate inputs apply throughout.')
        return export('figs14',fig,[('plotted_responses',pd.concat(plotted,ignore_index=True)),
            ('all_timing_responses',timing),('all_heat_responses',heat)],caption,
            [folder/'timing_responses.csv',folder/'heat_responses.csv',folder/'summary.json'])


def graphical_abstract():
    height=10.0
    operators=pd.read_csv(EVIDENCE/'observations/paired_contrasts.csv')
    dated=float(operators[operators.protocol.eq('spatial')&operators.cohort.eq('native_dated_events')
        &operators.family.eq('residual_MLP')&operators.metric.eq('mae_days')].value.iloc[0])
    warm=pd.read_csv(EVIDENCE/'calibration/warm_weather/direct_warm/scores.csv')
    warm_gain=float(warm[warm.source.eq('all')&warm.model.eq('residual_MLP')&warm.metric.eq('mae_minus_beta_d')].value.iloc[0])
    heat=pd.read_csv(EVIDENCE/'climate/heat_ensemble_responses.csv')
    q=heat[heat.scenario.eq('ssp585')&heat.cohort.eq('four_model_heat_complete')&heat.en_zone.eq('all')&heat.threshold_c.eq(30)]
    low,high=float(q.change_d.min()),float(q.change_d.max())
    evidence=pd.DataFrame([
        dict(component='Native dated events',value=dated,unit='MLP-minus-beta MAE, d',interpretation='Spatial improvement'),
        dict(component='Warm-weather holdout',value=warm_gain,unit='MLP-minus-beta MAE, d',interpretation='Paired interval spans zero'),
        dict(component='SSP5-8.5 heat exposure',value=low,unit='Exposure increase, d',interpretation='Minimum across four original models'),
        dict(component='SSP5-8.5 heat exposure',value=high,unit='Exposure increase, d',interpretation='Maximum across four original models')])
    descriptions=[('Native definitions','Dated-event gains persist\nAssessment gains partly reflect\nwider occupancy intervals'),
        ('Domain transfer',f'Warm-weather MLP gain\n{abs(warm_gain):.2f} d; paired interval\nincludes zero'),
        ('Projected exposure',f'Increase of {low:.2f}–{high:.2f} d\nMediterranean South leads\nabsolute exposure in 20/20 cases')]
    with plt.rc_context(common.STYLE):
        fig=canvas(height);ax=fig.add_axes([0,0,1,1]);ax.set(xlim=(0,19),ylim=(0,height));ax.axis('off')
        ax.text(9.5,9.3,'Phenology evaluation and projected maize heat exposure',ha='center',va='center',weight='bold')
        for i,(label,text) in enumerate(descriptions):
            x=.4+6.3*i
            ax.add_patch(FancyBboxPatch((x,3.75),5.6,3.9,boxstyle='round,pad=.1',facecolor='#F3F7F9',edgecolor='#8A9DA7',lw=.9))
            ax.text(x+2.8,6.9,label,ha='center',va='center',weight='bold')
            wrapped='\n'.join(textwrap.fill(part,width=25) for part in text.split('\n'))
            ax.text(x+2.8,5.25,wrapped,ha='center',va='center',linespacing=1.4)
            if i<2:ax.annotate('',xy=(x+6.13,5.6),xytext=(x+5.8,5.6),arrowprops=dict(arrowstyle='->',color='#657F8D'))
        ax.text(9.5,2.6,'Stable absolute hotspot; sensitive magnitudes and developmental responses',ha='center',va='center')
        ax.text(9.5,1.45,'Fixed sowing, fitted parameters and historical climate context',ha='center',va='center',color='#526E7D')
        caption=('Graphical abstract. Native observation operators, a warm-weather holdout and SSP heat-exposure '
            'projections provide distinct evidence for climate-impact applications. Exposure refers to '
            'daily Tmax ≥30 °C between harmonized flowering-proxy and milk outputs, averaged over the '
            'same 4,279 locations and five GCMs under SSP5-8.5. The twenty combinations comprise four '
            'original models and five GCMs; shared beta components limit independence.')
        return export('graphical_abstract',fig,[('displayed_evidence',evidence)],caption,
            [EVIDENCE/'observations/summary.json',EVIDENCE/'calibration/summary.json',EVIDENCE/'climate/heat_ensemble_responses.csv'])


def build_all():
    result = [*build_observation_figures(),projection_support(),projected_heat(),
        calibration_controls(),warm_holdout(),beta_projection_sensitivity(),graphical_abstract()]
    if (EVIDENCE/'source_balance/summary.json').exists():
        from .source_balance_figures import build_all as balanced_figures
        result.extend(balanced_figures())
    if (EVIDENCE/'timing_exposure/verification.json').exists():
        from .timing_exposure_figures import build_figures
        result.extend(build_figures())
    if (EVIDENCE/'timing_exposure/window_prediction_scores.csv').exists():
        from .window_prediction_figure import build as consolidated_window_predictions
        result.append(consolidated_window_predictions())
        from .model_choice import build_figure as regional_model_choice
        result.append(regional_model_choice())
    return result


if __name__ == '__main__':
    print(json.dumps(build_all(),indent=2))
