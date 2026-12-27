"""Narrative main figures: error distributions, development windows and hot days."""
from pathlib import Path
from .three_model_export import finish
import json
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import shapefile

from plotting import common
from .figures import canvas,axis
from .three_model_config import EVIDENCE,PUBLICATION,FAMILIES as SELECTED,NAMES,OUT as REVISION_OUT
FAMILIES=list(SELECTED)
from .model_choice import SOURCE,ZONES
from .timing_exposure_figures import _check_labels
OUT=REVISION_OUT / "story"

INK='#263F4C'
HOT='#BF613A'
REGION_COLORS={'ATC':'#315F85','MDS':'#A96536'}
PROTOCOLS=[('random','Grouped random','o'),('spatial','Spatial','s'),
           ('temporal_2011','Later years','D')]
SHORT=dict(zip(FAMILIES,['Linear','Beta','Beta + MLP']))


def _clean(ax,grid='x'):
    ax.spines[['top','right']].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis=grid,color='#E0E7EA',lw=.6)


def _finish(stem,fig,tables,caption,**extra):
    _check_labels(fig)
    return finish(PUBLICATION,stem,fig,tables,caption,
        inputs=[Path(__file__),OUT/'verification.json',
            REVISION_OUT/'historical/verification.json',common.BASEMAP],
        extra=dict(visual_revision='Phenology narrative, 2026-11-12',
            all_text_collision_checked=True,new_fits=False,new_resampling=False,
            model_colors={f:common.MODEL_COLORS[f] for f in FAMILIES},**extra))


def _basemap(ax,small=False):
    # Equirectangular map at50°N; ticks are genuine longitude/latitude values.
    reader=shapefile.Reader(str(common.BASEMAP))
    for shape in reader.shapes():
        points=np.asarray(shape.points)
        if not len(points) or (points[:,0].max() < -12 or points[:,0].min() > 35 or
                              points[:,1].max() < 34 or points[:,1].min() > 65):continue
        parts=[*shape.parts,len(points)]
        for a,b in zip(parts[:-1],parts[1:]):
            p=points[a:b]
            ax.fill(p[:,0],p[:,1],facecolor='#F1F3F3',edgecolor='#B7C1C6',lw=.45,zorder=0)
    ax.set(xlim=(-12,35),ylim=(34,65),aspect=1/np.cos(np.deg2rad(50)))
    xticks=[0,20] if small else [-10,0,10,20,30]
    yticks=[40,60] if small else [35,45,55,65]
    ax.set_xticks(xticks,labels=[f'{abs(x)}°'+('W' if x<0 else 'E' if x>0 else '') for x in xticks])
    ax.set_yticks(yticks,labels=[f'{y}°N' for y in yticks])
    ax.grid(color='#E0E6E9',lw=.4,zorder=0)
    ax.tick_params(length=0,pad=5)


def build_accuracy(tables,scores):
    height=19.5;curves=tables['error_ecdf']
    shown=scores[scores.protocol.isin([p for p,_,_ in PROTOCOLS]) &
        scores.metric.isin(['mae_days','bias_days']) & scores.family.isin(FAMILIES)]
    upper=float(np.ceil(curves.absolute_error_d.max()/100)*100)
    with plt.rc_context(common.STYLE):
        fig=canvas(height)
        for j,(protocol,title,_) in enumerate(PROTOCOLS):
            ax=axis(fig,(2.0+5.65*j,11.65,4.45,4.5),height,'abc'[j])
            ax.texts[0].set_position((-.14,1.13))
            for family in FAMILIES:
                q=curves[curves.protocol.eq(protocol)&curves.family.eq(family)]
                ax.step(np.r_[0,q.absolute_error_d,upper],
                    100*np.r_[0,q.cumulative_fraction,1],where='post',
                    color=common.MODEL_COLORS[family],lw=1.35)
            ax.set_xscale('function',functions=(np.log1p,np.expm1))
            ticks=[v for v in [0,3,10,30,300] if v<=upper]
            ax.set(xlim=(0,upper),xticks=ticks,xticklabels=[str(v) for v in ticks],
                ylim=(0,100),yticks=[0,50,100],
                ylabel='Cumulative (%)' if j==0 else '',xlabel='Absolute error (d)')
            ax.set_title(title,fontsize=12,pad=14,color=INK)
            ax.tick_params(axis='y',labelleft=j==0)
            _clean(ax,'y')
        fig.legend(handles=[Line2D([],[],color=common.MODEL_COLORS[f],lw=2,label=NAMES[f])
            for f in FAMILIES],loc='upper center',bbox_to_anchor=(.54,.995),
            ncol=3,frameon=False,columnspacing=1.)
        fig.text(.53,9.7/height,'Distribution axes use log(1 + error) spacing',
                 ha='center',color=INK)
        for j,(metric,title,limits,ticks) in enumerate([
                ('mae_days','Mean absolute error',(6.,10.3),[6,8,10]),
                ('bias_days','Signed bias',(-8.,1.5),[-8,-4,0])]):
            ax=axis(fig,(3.65+8.15*j,2.2,6.2,6.0),height,'de'[j])
            ax.texts[0].set_position((-.08,1.035))
            for k,(protocol,_,marker) in enumerate(PROTOCOLS):
                q=shown[shown.metric.eq(metric)&shown.protocol.eq(protocol)].set_index('family').loc[FAMILIES]
                for i,family in enumerate(FAMILIES):
                    r=q.loc[family]
                    ax.errorbar(r.value,i+(k-1)*.20,
                        xerr=[[r.value-r.low],[r.high-r.value]],fmt=marker,
                        color=common.MODEL_COLORS[family],mfc=common.MODEL_COLORS[family] if k==0 else 'white',
                        ms=4.5,capsize=2.5,lw=1.1)
            if metric=='bias_days':ax.axvline(0,color='#81949D',ls='--',lw=.9)
            ax.set(xlim=limits,xticks=ticks,ylim=(len(FAMILIES)-.3,-.7),yticks=range(len(FAMILIES)),
                yticklabels=[NAMES[f] for f in FAMILIES] if j==0 else [],xlabel='Days')
            ax.set_title(title,fontsize=12,pad=15,color=INK)
            ax.tick_params(axis='y',length=0,pad=7)
            _clean(ax)
        fig.legend(handles=[Line2D([],[],marker=m,ls='',color=INK,
            mfc=INK if p=='random' else 'white',label=t) for p,t,m in PROTOCOLS],
            loc='lower center',bbox_to_anchor=(.55,.005),ncol=3,frameon=False)
        caption=('Fig. 3. Error distributions and mean phenology prediction skill. '
            '(a–c) Empirical cumulative distributions of absolute errors in grouped random, '
            'buffered spatial and later-year validation, using the original common-finite '
            'records and equal record weights. Curves retain the zero-error mass and complete '
            'tails; rank thinning for display has maximum vertical error below 0.1 percentage '
            'point. Horizontal spacing is log(1 + error), with ticks labelled in days. '
            '(d, e) Original pooled MAE and signed bias with pointwise 95% whole-weather-cell '
            'bootstrap intervals, conditional on saved fits. These horizontal ranges differ. '
            'Bias is simulated minus observed: negative values indicate earlier predictions. '
            'Colours identify models; symbols identify validation designs. Later-year '
            'calibration precedes 2011 and testing begins in 2011. Validation populations differ '
            'and do not isolate warming. DWD dated-event and C2D2 assessment errors retain '
            'their source-native operators: zero includes compatible stage assessments and '
            'does not imply exact biological onset. Every mean is independently reproduced '
            'from the same record errors. Full-precision scores, intervals and distribution '
            'knots accompany the workbook.')
        return _finish('fig3',fig,[('plotted_score_intervals',shown),('error_ecdf',curves),
            ('score_replay',tables['score_replay']),('source_scores',scores)],caption,panels=5)


def build_regional(tables,effects,interactions):
    height=19.5;windows=tables['regional_mean_windows']
    local=pd.read_csv(REVISION_OUT/'historical/location_contrasts.csv')
    direct=interactions[interactions.method.eq('weather_cell')&interactions.en_zone.eq('MDS')&
                        interactions.metric.isin(['start_d','duration_d'])]
    families=[f for f in FAMILIES if f!='nonlinear_T']
    lo=float(np.floor(windows.start_d.min()/10)*10-5)
    hi=float(np.ceil(windows.end_d.max()/10)*10+5)
    with plt.rc_context(common.STYLE):
        fig=canvas(height)
        fig.text(.55,18.9/height,'Where the development window falls',
                 ha='center',fontweight='bold',color=INK)
        locator=axis(fig,(1.7,10.6,4.4,6.8),height,None)
        _basemap(locator,small=True)
        locator.scatter(local.longitude,local.latitude,s=1.5,color='#C8D0D4',lw=0,zorder=2)
        for zone in ['ATC','MDS']:
            q=local[local.en_zone.eq(zone)]
            locator.scatter(q.longitude,q.latitude,s=4,color=REGION_COLORS[zone],lw=0,zorder=3)
        locator.set_title('Matched locations',fontsize=12,pad=12,color=INK)
        locator.legend(handles=[Line2D([],[],marker='o',ls='',color=REGION_COLORS[z],label=z)
            for z in ['ATC','MDS']],loc='lower center',bbox_to_anchor=(.5,-.44),
            frameon=False,ncol=2,handletextpad=.3,columnspacing=.8)
        for i,(zone,title,bottom) in enumerate([('ATC','Atlantic Central (ATC)',13.75),
                                              ('MDS','Mediterranean South (MDS)',8.95)]):
            ax=axis(fig,(9.1,bottom,9.1,3.15),height,'ab'[i])
            q=windows[windows.en_zone.eq(zone)].set_index('family').loc[FAMILIES]
            for j,family in enumerate(FAMILIES):
                r=q.loc[family];color=common.MODEL_COLORS[family]
                ax.broken_barh([(r.start_d,r.duration_d)],(j-.17,.34),facecolors=color,alpha=.30,lw=0)
                ax.plot([r.start_d,r.end_d],[j,j],lw=1.1,color=color)
                ax.scatter([r.start_d],[j],marker='o',s=24,color=color,zorder=4)
                ax.scatter([r.end_d],[j],marker='s',s=24,color=color,zorder=4)
            ax.set(xlim=(lo,hi),xticks=np.arange(np.ceil(lo/20)*20,hi,20),
                ylim=(len(FAMILIES)-.45,-.55),yticks=range(len(FAMILIES)),yticklabels=[SHORT[f] for f in FAMILIES],
                xlabel='Days after sowing' if i==1 else '')
            ax.set_title(title,fontsize=12,pad=13,color=INK)
            if i==0:ax.tick_params(axis='x',labelbottom=False)
            ax.tick_params(axis='y',length=0,pad=6)
            _clean(ax)
        fig.legend(handles=[Line2D([],[],marker='o',ls='',color=INK,label='Flowering'),
            Line2D([],[],marker='s',ls='',color=INK,label='Milk stage')],loc='upper center',
            bbox_to_anchor=(.69,.95),ncol=2,frameon=False)
        fig.text(.55,6.75/height,'Mediterranean South − Atlantic Central',
                 ha='center',fontweight='bold',color=INK)
        for col,(metric,limits,ticks) in enumerate([
                ('start_d',(-21,8),[-20,-10,0,5]),('duration_d',(-11,4.5),[-10,-5,0,4])]):
            ax=axis(fig,(3.0+8.5*col,1.65,6.05,4.1),height,'cd'[col])
            q=direct[direct.metric.eq(metric)].set_index('family').loc[families]
            ax.axvline(0,color='#81949D',ls='--',lw=.9)
            for j,family in enumerate(families):
                r=q.loc[family]
                ax.errorbar(r.value,j,xerr=[[r.value-r.low],[r.high-r.value]],
                    fmt=['o','s','D','^'][j],color=common.MODEL_COLORS[family],ms=5,capsize=3,lw=1.25)
                ax.annotate(f'{r.value:+.2f}'.replace('-','−'),(r.value,j),xytext=(0,7),
                    textcoords='offset points',ha='center',va='bottom',color=INK,
                    bbox=dict(facecolor='white',edgecolor='none',pad=.1))
            ax.set(xlim=limits,xticks=ticks,ylim=(len(families)-.35,-.95),yticks=range(len(families)),
                yticklabels=[NAMES[f].replace(' thermal','\nthermal') for f in families] if col==0 else [],
                xlabel=('Flowering interaction (d)' if col==0 else 'Duration interaction (d)'))
            ax.tick_params(axis='y',length=0,pad=7);_clean(ax)
        caption=('Fig. 4. Development windows reveal regional consequences of model choice. '
            'The locator shows observation locations, highlighting ATC and MDS within the '
            'shared historical population; it does not delineate full environmental-zone '
            'boundaries. (a, b) Regional mean flowering-proxy and milk dates for three models. '
            'Circles and squares mark the mean endpoints; connecting bands show mean '
            'flowering-to-milk duration, not confidence intervals. The same days-after-sowing '
            'scale is used in both regions. Dates are averaged within observation location '
            'before equal-location regional means. Regional mean windows are descriptive '
            'and are never integrated over mean weather to estimate exposure. (c, d) Direct '
            'MDS-minus-ATC interactions in model-minus-beta flowering and duration effects, '
            'with the recalculated simultaneous 95% bands for 54 regional interactions. Their '
            'horizontal ranges differ. All three models share 52,669 sequences at 4,521 '
            'locations. Inference conditions on saved fits and regional observation mixtures; '
            'native flowering criteria remain source specific. Full ten-region effects, '
            'their 60-contrast simultaneous bands, direct interactions and spatial-block '
            'sensitivities remain in the workbook and Fig. S1. Map: equirectangular at 50° N; '
            'zone codes are defined in Table S2.')
        return _finish('fig4',fig,[('regional_mean_windows',windows),('displayed_interactions',direct),
            ('regional_effects',effects),('regional_interactions',interactions),
            ('locator_observation_locations',local)],caption,panels=4,
            regional_simultaneous_family=60,interaction_simultaneous_family=54)


def build_exposure(tables):
    height=20.3;case=tables['case_windows'].set_index('family').loc[FAMILIES]
    weather=tables['case_weather'];segments=tables['case_hot_segments']
    population=tables['map_model_range'];zones=tables['zone_exposures']
    lo=float(np.floor(case.start_d.min()/5)*5-5)
    hi=float(np.ceil(case.end_d.max()/5)*5+5)
    ticks=np.arange(np.ceil(lo/10)*10,hi,10)
    with plt.rc_context(common.STYLE):
        fig=canvas(height)
        ax=axis(fig,(3.5,16.4,12.5,2.35),height,'a')
        q=weather[weather.day_after_sowing.between(lo,hi)]
        x=q.day_after_sowing.to_numpy();y=q.Tmax_C.to_numpy()
        ax.step(np.r_[x,x[-1]+1],np.r_[y,y[-1]],where='post',color='#546C77',lw=1.2)
        ax.fill_between(np.r_[x,x[-1]+1],30,np.r_[y,y[-1]],where=np.r_[y,y[-1]]>=30,
            step='post',color=HOT,alpha=.30)
        ax.axhline(30,color=HOT,ls='--',lw=.9)
        ax.set(xlim=(lo,hi),xticks=ticks,ylabel='Tmax (°C)')
        ax.tick_params(axis='x',labelbottom=False)
        ax.set_title(f'One matched MDS sequence · {int(case.year.iloc[0])}',fontsize=12,pad=13,color=INK)
        _clean(ax,'y')
        bars=axis(fig,(3.5,11.8,12.5,3.45),height,'b')
        for j,family in enumerate(FAMILIES):
            r=case.loc[family];color=common.MODEL_COLORS[family]
            bars.broken_barh([(r.start_d,r.duration_d)],(j-.18,.36),
                facecolors=color,alpha=.24,lw=0)
            s=segments[segments.family.eq(family)]
            bars.broken_barh(list(zip(s.start_d,s.weight_d)),(j-.18,.36),facecolors=HOT,lw=0)
            bars.plot(r.start_d,j,marker='o',color=color,ms=4.5)
            bars.plot(r.end_d,j,marker='s',color=color,ms=4.5)
            bars.text(1.055,j,f'{r.hot_30_d:.2f}',transform=bars.get_yaxis_transform(),
                ha='left',va='center',color=HOT,fontweight='bold')
        bars.set(xlim=(lo,hi),xticks=ticks,ylim=(len(FAMILIES)-.4,-.6),yticks=range(len(FAMILIES)),
            yticklabels=[NAMES[f] for f in FAMILIES],xlabel='Days after sowing')
        bars.tick_params(axis='y',length=0,pad=7);_clean(bars)
        fig.text(17.2/19,15.5/height,'Hot days',ha='center',color=HOT)
        fig.legend(handles=[Patch(facecolor='#A9B7BE',alpha=.5,label='Predicted window'),
            Patch(facecolor=HOT,label='Within-window Tmax ≥30 °C')],
            loc='upper center',bbox_to_anchor=(.55,.53),ncol=2,frameon=False)

        m=axis(fig,(1.35,2.5,7.8,6.0),height,'c')
        m.texts[0].set_position((-.16,1.07))
        _basemap(m)
        points=m.scatter(population.longitude,population.latitude,c=population.range_d,
            s=4,lw=0,cmap='cividis',vmin=0,vmax=10,zorder=3)
        m.set_title('Population disagreement',fontsize=12,pad=15,color=INK)
        cbax=fig.add_axes([2.6/19,1.35/height,5.4/19,.25/height])
        cb=fig.colorbar(points,cax=cbax,orientation='horizontal',extend='max')
        cb.set_ticks([0,5,10]);cb.set_label('Mean within-sequence range (d)',fontsize=12)
        order=['MDS','MDN','MDM','PAN','LUS','CON','ATC','ATN','NEM','ALS']
        d=axis(fig,(12.0,2.5,6.2,6.0),height,'d')
        d.texts[0].set_position((-.14,1.035))
        for i,zone in enumerate(order):
            q=zones[zones.en_zone.eq(zone)].set_index('family').loc[FAMILIES]
            d.hlines(i,q.hot_30_d.min(),q.hot_30_d.max(),color='#A7B5BE',lw=2,zorder=1)
            for j,family in enumerate(FAMILIES):
                d.plot(q.loc[family,'hot_30_d'],i+(j-(len(FAMILIES)-1)/2)*.16,marker=['o','s','D','^','v'][j],
                       ms=3.1,color=common.MODEL_COLORS[family],ls='',zorder=3)
        d.set(xlim=(0,21),xticks=[0,10,20],ylim=(9.6,-.6),yticks=range(10),
              yticklabels=order,xlabel='Mean heat exposure (d)')
        d.set_title('Regional model means',fontsize=12,pad=15,color=INK)
        d.tick_params(axis='y',length=0,pad=7);_clean(d)
        caption=('Fig. 6. From predicted development windows to historical heat exposure. '
            '(a, b) A previously fixed Mediterranean South example in 2019 uses identical '
            'daily Tmax and the three actual saved model windows. Orange segments show '
            'fractional overlap with days at Tmax ≥30 °C; the right-hand numbers give '
            'exposure in days. Endpoint circles/squares mark flowering-proxy/milk predictions. '
            'Independent daily-interval integration reproduces all three archived exposures. '
            'The case was selected near median recorded exposure and duration in the recorded-window '
            'sensitivity cohort, without selecting on model disagreement. It is an illustration, '
            'not a population estimate or observed-error comparison. (c) Recalculated mean '
            'within-sequence across-model exposure ranges at 4,521 observation locations. '
            'The colourbar extension marks values above 10 d. (d) Equal-location '
            'regional exposure means for all three models; colours match panel b and grey '
            'segments span the regional model means, not confidence intervals. Within-sequence '
            'ranges in (c) differ from ranges of regional means in (d). Population summaries '
            'retain the same 52,669 spatial-test sequences in 22 countries. They describe '
            'simulated exposure disagreement, not measured crop injury. Source-native '
            'flowering criteria remain distinct. Map: equirectangular at 50° N, Natural Earth; '
            'zone codes are defined in Table S2.')
        return _finish('fig6',fig,[('case_weather',weather),('case_windows',case.reset_index()),
            ('case_hot_segments',segments),('map_model_range',population),('zone_exposures',zones),
            ('overall_exposures',tables['overall_exposures']),
            ('availability',tables['availability'])],caption,panels=4,
            illustration_unit=int(case.u.iloc[0]),population_locations=4521,population_sequences=52669)


def integrate(article,supplement):
    for _,paragraphs in article['sections']:
        paragraphs[:]=[p.replace('(Fig. 3a–c)','(Fig. 3d)').replace(
            '(99.3% of eligible sequences; Fig. 6)',
            '(99.3% of eligible sequences; Fig. 6c–d)') for p in paragraphs]
    return article,supplement


def build_all(tables, historical):
    return [build_accuracy(tables,historical['overall_scores']),
        build_regional(tables,historical['regional_effects'],historical['regional_interactions']),
        build_exposure(tables)]
