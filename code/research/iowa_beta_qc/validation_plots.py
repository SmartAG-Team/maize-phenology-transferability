"""Publication-only selection of random, spatial and 2011 temporal validation."""

from data_paths import release_directory

from pathlib import Path

import json

import numpy as np

import pandas as pd

import matplotlib.pyplot as plt

from .data import BASE

from . import figures as f

def published_frame(frame):
    from model.common.schema import FAMILIES
    frame = frame.copy()
    if 'protocol' in frame:
        frame = frame[frame.protocol.isin(['random', 'spatial', 'temporal_2011'])]
    if 'case' in frame:
        frame = frame[~frame['case'].astype(str).str.contains('before2016', regex=False)]
    if 'cutoff' in frame:
        frame = frame[~frame.cutoff.eq(2016)]
    for column in ['family', 'model']:
        if column in frame:
            frame = frame[frame[column].isin(FAMILIES)]
    if 'family_set' in frame:
        frame['family_set'] = 'all_five'
    return frame

def selection_history(base=BASE):
    base=release_directory(base);histories=[];choices=[];sources=[]
    for path in sorted((base/'fits').glob('*/fit_receipt.json')):
        receipt=json.loads(path.read_text());case=receipt['signature']['case']
        if case['joint_weight']!=.25 or case.get('cutoff')==2016 or 'before2016' in path.parent.name:
            continue
        sources.append(path)
        for family,selected in receipt['fitting']['selected'].items():
            for record in selected.get('candidates',[]):
                histories.append(dict(case=path.parent.name,**case,family=family,**record))
            choices.append(dict(case=path.parent.name,**case,family=family,
                selected_steps=selected.get('selected_steps',np.nan)))
    history,choice=pd.DataFrame(histories),pd.DataFrame(choices)
    if choice.case.nunique()!=11:raise ValueError('Eleven published validation fits required')
    h=10.8
    with plt.rc_context(f.common.STYLE):
        fig=f.new_figure(h)
        for j,family in enumerate(['residual_MLP','thermal_transformer']):
            ax=f.axis(fig,2.2 if j==0 else 10.6,2.0,6.6 if j==0 else 7.0,7.1,h,chr(97+j))
            q=choice[choice.family.eq(family)]
            for p,(protocol,color) in enumerate(zip(['random','spatial','temporal'],f.PCOLORS)):
                values=q[q.protocol.eq(protocol)].selected_steps.to_numpy(float)
                ax.scatter(p+np.linspace(-.14,.14,len(values)),values,color=color,
                    marker='o' if j==0 else 's',s=28,alpha=.75)
            ax.set(ylim=(-80,2680),xticks=range(3),xticklabels=['Random','Spatial','Temporal'],
                yticks=[0,640,1280,1920,2560],ylabel='Selected optimization updates' if j==0 else '')
            ax.tick_params(axis='x',rotation=25)
        return f.finish(base,'figs2',fig,[('selected_updates',choice),('source_validation_history',history)],
            'Fig. S2. Calibration-group optimization budgets selected for (a) MLP and (b) Transformer. '
            'Each symbol represents one fitted split: five grouped random folds, five spatial folds and one temporal split at 2011. '
            'Budgets extend through 640, 1,280 and 2,560 updates when the maximum candidate improves availability or improves selection loss '
            'by more than 0.001 at unchanged availability. Complete internal-validation histories are retained in the workbook.',
            [*sources,Path(__file__)])

def shared_errors(base=BASE):
    from .large_area import OUT
    base=release_directory(base);path=OUT/'agreement_scores.csv'
    agreement=pd.read_csv(path);agreement=agreement[agreement.protocol.isin(['spatial','temporal_2011'])].copy()
    a=agreement[agreement.family_set.eq('all_six')&agreement.stage.eq('all')&
        agreement.metric.eq('shared_error_gt7_fraction')&agreement.spread_limit_d.ne('all')].copy()
    a['spread_limit_d']=a.spread_limit_d.astype(float)
    h=10.6
    with plt.rc_context(f.common.STYLE):
        fig=f.new_figure(h);ax=f.axis(fig,2.45,1.65,15.8,7.3,h,None)
        for protocol,color,label,marker in [('spatial','#0072B2','Spatial','o'),
                ('temporal_2011','#D55E00','Temporal (2011)','s')]:
            q=a[a.protocol.eq(protocol)].sort_values('spread_limit_d')
            ax.errorbar(q.spread_limit_d,100*q.value,yerr=100*np.array([q.value-q.low,q.high-q.value]),
                color=color,marker=marker,ms=6,lw=1.5,capsize=3,label=label)
        ax.set(xlim=(.65,5.35),ylim=(0,40),xticks=[1,2,3,5],yticks=[0,10,20,30,40],
            xlabel='Maximum allowed difference among predictions (d)',ylabel='Shared error >7 d (%)')
        ax.grid(axis='y',color='#E1E6E9',lw=.6)
        ax.legend(loc='upper center',bbox_to_anchor=(.5,1.19),ncol=2,frameon=False)
        ax.spines['top'].set_visible(False);ax.spines['right'].set_visible(False)
        return f.finish(base,'fig16',fig,[('plotted_estimates',a),('threshold_sensitivity',agreement)],
            'Fig. 16. Shared errors despite agreement among models. '
            'Each point gives the percentage of dated DWD records for which all five models err by more than 7 d in the same direction, '
            'conditional on the latest minus earliest prediction being no greater than the horizontal-axis threshold. '
            'Bars show pointwise 95% weather-grid-cell bootstrap intervals. At the 3 d threshold, the denominators are 37,887 spatial-test '
            'and 13,125 temporal-test records. Threshold groups are nested and validation cohorts overlap. Growth stage assessments are excluded '
            'because interval-distance agreement does not measure agreement among predicted arrival dates.',[path,Path(__file__)])

def controlled_response(base=BASE):
    from .large_area import OUT
    base=release_directory(base);scores=pd.read_csv(OUT/'temperature_scores.csv');windows=pd.read_csv(OUT/'window_response_scores.csv')
    q=scores[scores.source.eq('all')&scores.stage.eq('R6')&scores.en_zone.eq('all')&scores.weighting.eq('equal_weather_cell')&scores.family.isin(f.FAMILIES)]
    w=windows[windows.restriction.eq('all')&windows.window.eq('VT_to_R6')&windows.family.isin(f.FAMILIES)]
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator
    rows=[];h=16.9
    with plt.rc_context(f.common.STYLE):
        fig=f.new_figure(h)
        handles=[Line2D([],[],color='#384750',marker='o',lw=0,label='Daily weather +2 °C'),
            Line2D([],[],color='#384750',marker='D',mfc='white',lw=0,label='Daily weather and MAT +2 °C')]
        fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.54,.99),ncol=1,frameon=False)
        for letter,frame,bottom,label in [('a',q,9.3,'Change in simulated R6 date (d)'),('b',w,1.5,'Change in simulated VT–R6 duration (d)')]:
            ax=f.axis(fig,4.3,bottom,14,5.2,h,letter)
            ax.set(yticks=range(len(f.FAMILIES)),yticklabels=[f.NAMES[k] for k in f.FAMILIES],ylim=(len(f.FAMILIES)-.4,-.6),xlabel=label)
            ax.grid(axis='x',color='#E1E6E9',lw=.6);ax.axvline(0,lw=.8,color='#6E7B83')
            shown=frame[frame.metric.isin(['weather','both'])];low=min(shown.low.min(),0);high=max(shown.high.max(),0);pad=(high-low)*.1
            ax.set_xlim(low-pad,high+pad);ticks=MaxNLocator(6).tick_values(low-pad,high+pad);ax.set_xticks(ticks[(ticks>=low-pad)&(ticks<=high+pad)])
            for i,family in enumerate(f.FAMILIES):
                selected=frame[frame.family.eq(family)].set_index('metric');a,b=selected.loc['weather'],selected.loc['both']
                ax.plot([a.value,b.value],[i-.14,i+.14],color=f.COLORS[family],lw=.9,alpha=.7)
                for j,(scenario,row) in enumerate([('weather',a),('both',b)]):
                    y=i+(-.14 if j==0 else .14)
                    ax.errorbar(row.value,y,xerr=[[row.value-row.low],[row.high-row.value]],fmt='o' if j==0 else 'D',
                        color=f.COLORS[family],mfc=f.COLORS[family] if j==0 else 'white',mew=1.2,ms=5.5,capsize=2,lw=1.3)
                    rows.append(dict(row,panel=f'({letter})',scenario=scenario,y=y))
            for side in ['top','right','left']:ax.spines[side].set_visible(False)
            ax.tick_params(axis='y',length=0,pad=7)
        return f.finish(base,'fig17',fig,[('plotted_estimates',pd.DataFrame(rows)),('all_stage_responses',scores),('development_intervals',windows)],
            'Fig. 17. Climate-reference inputs alter temperature responses. (a) Change in simulated R6 date and (b) change in VT–R6 duration '
            'under a uniform 2 °C increase in daily minimum and maximum temperatures, with reference MAT fixed or also increased by 2 °C. '
            'Both panels use the same 19,581 R6-observed sequences at 2,269 weather cells with finite predictions under all compared conditions. '
            'Points are equal-cell means; bars are pointwise 95% intervals from 2,000 weather-cell bootstrap draws. Negative values indicate '
            'advancement or shortening. Sowing dates, diurnal range, photoperiod and fitted parameters remain fixed. Reference MAT describes 1981–2010.',
            [OUT/'temperature_scores.csv',OUT/'window_response_scores.csv',Path(__file__)])
