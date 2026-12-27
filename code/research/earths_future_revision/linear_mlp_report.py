"""Native scientific figures and a concise PDF readout for the isolated trial."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from plotting import common
from .linear_mlp_trial import OUT
from .linear_mlp_evaluation import FAMILIES,NAMES
from .timing_exposure_figures import _check_labels
from .figures import canvas,axis

COLORS={'T':'#0072B2','linear_MLP':'#0072B2','nonlinear_T':'#E69F00','residual_MLP':'#E69F00'}
INK='#263F4C'


def _finish(out,stem,fig,tables,caption,inputs):
    _check_labels(fig)
    old=common.MODEL_COLORS;common.MODEL_COLORS=COLORS
    try:return common._finish(out,stem,fig,tables,caption,inputs=[*inputs,Path(__file__)],
        extra=dict(trial='linear_mlp_trial_20261113',all_text_collision_checked=True,
            common_support=True,new_fits=True,published_manuscript_changed=False))
    finally:common.MODEL_COLORS=old


def _clean(ax,grid='y'):
    ax.spines[['top','right']].set_visible(False);ax.grid(axis=grid,color='#E0E7EA',lw=.6);ax.set_axisbelow(True)


def _row(frame,**keys):
    q=frame
    for key,val in keys.items():q=q[q[key].eq(val)]
    if len(q)!=1:raise ValueError('Ambiguous figure selection: '+str(keys))
    return q.iloc[0]


def accuracy(out=OUT):
    out=Path(out);report=out/'report';report.mkdir(exist_ok=True)
    scores=pd.read_csv(out/'analysis/overall_scores.csv')
    heat=pd.read_csv(out/'analysis/recorded_window_scores.csv')
    height=19.5
    with plt.rc_context(common.STYLE):
        fig=canvas(height)
        for i,(protocol,title) in enumerate([('spatial','Spatial validation'),('temporal_2011','Later-year validation')]):
            ax=axis(fig,(2.0+9.1*i,12.05,6.45,4.9),height,'ab'[i])
            for base,families in [('linear',['T','linear_MLP']),('beta',['nonlinear_T','residual_MLP'])]:
                q=[_row(scores,protocol=protocol,metric='mae_days',family=f) for f in families]
                color=COLORS[families[0]];ys=[r.value for r in q]
                ax.plot([0,1],ys,color=color,lw=1.6)
                for x,r in enumerate(q):
                    ax.errorbar(x,r.value,yerr=[[r.value-r.low],[r.high-r.value]],fmt='o',
                        color=color,mfc='white' if x==0 else color,ms=5.5,capsize=3,lw=1.1)
                    other=_row(scores,protocol=protocol,metric='mae_days',family='residual_MLP' if base=='linear' else 'linear_MLP')
                    offset=(6,4) if x==0 else ((7,6) if r.value>=other.value else (7,-15))
                    ax.annotate(f'{r.value:.2f}',(x,r.value),xytext=offset,textcoords='offset points',
                        va='bottom' if offset[1]>0 else 'top',color=color)
            ax.set(xlim=(-.25,1.55),ylim=(6.0,10.1),xticks=[0,1],xticklabels=['Base','Base + MLP'],
                yticks=[6,7,8,9,10],ylabel='Pooled MAE (d)' if i==0 else '')
            ax.set_title(title,fontsize=12,pad=15);_clean(ax)
        fig.legend(handles=[Line2D([],[],color=COLORS[f],marker='o',label=l) for f,l in
            [('T','Linear base'),('nonlinear_T','Beta base')]],loc='upper center',bbox_to_anchor=(.53,.995),ncol=2,frameon=False)
        fig.text(.53,10.55/height,'Benefit of the learned correction',ha='center',fontweight='bold',color=INK)
        ax=axis(fig,(3.05,3.2,5.95,5.35),height,'c')
        prot=[('random','Grouped\nrandom'),('spatial','Spatial'),('temporal_2011','Later\nyears')]
        for j,(protocol,_) in enumerate(prot):
            r=_row(scores,protocol=protocol,metric='gain_interaction_days',family='linear_minus_beta')
            ax.plot([r.simultaneous_low,r.simultaneous_high],[j,j],color=INK,lw=1.)
            ax.plot([r.low,r.high],[j,j],color='#0072B2',lw=3.)
            ax.plot(r.value,j,'o',color=INK,ms=5)
            ax.annotate(f'{r.value:.2f}',(r.value,j),xytext=(0,9),textcoords='offset points',ha='center',color=INK)
        ax.axvline(0,color='#81949D',ls='--',lw=.9)
        ax.set(xlim=(0,3.15),xticks=[0,1,2,3],ylim=(2.65,-.65),yticks=range(3),
            yticklabels=[x[1] for x in prot],xlabel='Extra MLP gain on\nlinear base (d)')
        ax.tick_params(axis='y',length=0,pad=7);_clean(ax,'x')
        ax=axis(fig,(12.5,3.2,5.2,5.35),height,'d')
        labels=[]
        for j,(protocol,base,label) in enumerate([
            ('spatial','linear','Spatial:\nlinear'),('spatial','beta','Spatial:\nbeta'),
            ('temporal_2011','linear','Later years:\nlinear'),('temporal_2011','beta','Later years:\nbeta')]):
            r=_row(heat,protocol=protocol,threshold_c=30,outcome='exposure',metric='gain_days',family=base)
            color=COLORS['T' if base=='linear' else 'nonlinear_T']
            ax.errorbar(r.value,j,xerr=[[r.value-r.low],[r.high-r.value]],fmt='o',color=color,ms=5,capsize=3,lw=1.1)
            ax.annotate(f'{r.value:+.2f}'.replace('-','−'),(r.value,j),xytext=(0,7),textcoords='offset points',ha='center',color=color)
            labels.append(label)
        ax.axvline(0,color='#81949D',ls='--',lw=.9)
        ax.set(xlim=(-.23,.64),xticks=[-.2,0,.2,.4,.6],ylim=(3.7,-.7),yticks=range(4),
            yticklabels=labels,xlabel='Heat-exposure\nMAE reduction (d)')
        ax.tick_params(axis='y',length=0,pad=7);_clean(ax,'x')
        caption=('Experiment Fig. 1. Baseline formulation controls the gain from an MLP correction. '
            '(a, b) Pooled equal-record native day-scale MAE on identical four-model validation records; '
            'open/filled circles indicate uncorrected/corrected predictions. Whiskers show pointwise 95% '
            'whole-weather-cell bootstrap intervals. (c) Linear correction gain minus beta correction gain '
            'for three declared protocols. Thick blue intervals are pointwise 95%; thin dark intervals '
            'have Bonferroni familywise 95% coverage across those three interactions. Positive values favour '
            'a larger gain on linear. (d) Equal-location recorded-window heat-exposure MAE reductions at '
            'daily Tmax ≥30 °C, with pointwise 95% intervals; positive values improve accuracy. These '
            'window cohorts differ from pooled phenology records. All intervals use 4,000 resamples, '
            'conditional on fitted models; native observation operators remain distinct. Small corrected-model '
            'differences are not evidence of statistical equivalence. Full values and support are in the workbook.')
        return _finish(report,'trial_accuracy',fig,[('overall_scores',scores),('recorded_window_scores',heat)],caption,
            [out/'analysis/verification.json'])


def exposure(out=OUT):
    out=Path(out);report=out/'report';report.mkdir(exist_ok=True)
    region=pd.read_csv(out/'analysis/historical_regional_means.csv')
    ensemble=pd.read_csv(out/'climate/regional_ensemble_responses.csv')
    gcms=pd.read_csv(out/'climate/regional_gcm_responses.csv')
    windows=region[region.en_zone.eq('MDS')].set_index('family').loc[list(FAMILIES)]
    q=ensemble[ensemble.en_zone.eq('all')&ensemble.scenario.eq('ssp585')&ensemble.threshold_c.eq(30)].set_index('family').loc[list(FAMILIES)]
    g=gcms[gcms.en_zone.eq('all')&gcms.scenario.eq('ssp585')&gcms.threshold_c.eq(30)]
    height=18.8
    with plt.rc_context(common.STYLE):
        fig=canvas(height)
        ax=axis(fig,(4.0,11.35,13.7,5.2),height,'a')
        for i,f in enumerate(FAMILIES):
            r=windows.loc[f];color=COLORS[f]
            ax.broken_barh([(r.start_d,r.duration_d)],(i-.18,.36),facecolors=color,alpha=.25,lw=0,
                hatch='//' if f in ['linear_MLP','residual_MLP'] else None)
            ax.plot([r.start_d,r.start_d+r.duration_d],[i,i],color=color,lw=1.4)
            ax.plot(r.start_d,i,'o',color=color,ms=5);ax.plot(r.start_d+r.duration_d,i,'s',color=color,ms=5)
        ax.set(xlim=(45,105),xticks=[50,60,70,80,90,100],ylim=(3.6,-.6),yticks=range(4),
            yticklabels=[NAMES[f] for f in FAMILIES],xlabel='Days after sowing')
        ax.set_title('Mediterranean South · historical mean windows',fontsize=12,pad=16)
        ax.tick_params(axis='y',length=0,pad=6);_clean(ax,'x')
        fig.legend(handles=[Line2D([],[],marker='o',ls='',color=INK,label='Flowering proxy'),
            Line2D([],[],marker='s',ls='',color=INK,label='Milk stage')],loc='upper center',bbox_to_anchor=(.57,.995),ncol=2,frameon=False)
        ax=axis(fig,(4.0,2.3,5.7,5.25),height,'b')
        for i,f in enumerate(FAMILIES):
            r=q.loc[f];color=COLORS[f]
            ax.plot([r.baseline_exposure_d,r.future_exposure_d],[i,i],color=color,lw=2)
            ax.plot(r.baseline_exposure_d,i,'o',mfc='white',mec=color,ms=5)
            ax.plot(r.future_exposure_d,i,'s',color=color,ms=5)
        ax.set(xlim=(0,10),xticks=[0,5,10],ylim=(3.6,-.6),yticks=range(4),
            yticklabels=[NAMES[f] for f in FAMILIES],xlabel='Mean exposure (d)')
        ax.set_title('European exposure',fontsize=12,pad=18);ax.tick_params(axis='y',length=0,pad=6);_clean(ax,'x')
        ax=axis(fig,(11.6,2.3,6.1,5.25),height,'c')
        for i,f in enumerate(FAMILIES):
            r=q.loc[f];v=g[g.family.eq(f)].change_d.to_numpy();color=COLORS[f]
            ax.hlines(i,v.min(),v.max(),color=color,lw=1.1)
            ax.scatter(v,i+np.linspace(-.12,.12,len(v)),s=12,color=color)
            ax.plot(r.change_d,i,'D',color=color,ms=6)
        ax.set(xlim=(0,5.5),xticks=[0,2,4],ylim=(3.6,-.6),yticks=range(4),yticklabels=[],xlabel='Exposure increase (d)')
        ax.set_title('SSP5–8.5 change',fontsize=12,pad=18);_clean(ax,'x')
        fig.legend(handles=[Line2D([],[],marker='o',ls='',mfc='white',mec=INK,color=INK,label='1995–2014'),
            Line2D([],[],marker='s',ls='',color=INK,label='2041–2060')],loc='center',bbox_to_anchor=(.56,9.1/height),ncol=2,frameon=False)
        caption=('Experiment Fig. 2. Development and exposure after correcting the linear model. '
            '(a) Equal-location mean flowering-proxy-to-milk windows in Mediterranean South on identical '
            'historical sequences; hatching marks MLP-corrected models. Mean windows are descriptive '
            'and are never integrated over mean weather. (b) European baseline-to-future ≥30 °C '
            'heat-exposure means under SSP5–8.5, averaged over five GCMs. (c) Future-minus-baseline '
            'increases: diamonds show GCM means, dots individual GCMs and lines their full ranges. '
            'These ranges are not confidence intervals. All climate comparisons use the same common '
            'finite locations, fixed sowing and historical reference-climate predictors. Predicted '
            'regional shifts are not observed validation gains; exposure does not establish injury '
            'or yield loss. Support, thresholds and source data accompany the workbook.')
        return _finish(report,'trial_exposure',fig,[('historical_regional_means',region),('regional_climate_means',ensemble),('regional_GCMs',gcms)],caption,
            [out/'analysis/verification.json',out/'climate/verification.json'])


def readout(out=OUT):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
    from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,PageBreak,Image
    out=Path(out);report=out/'report';report.mkdir(exist_ok=True)
    overall=pd.read_csv(out/'analysis/overall_scores.csv');heat=pd.read_csv(out/'analysis/recorded_window_scores.csv')
    future=pd.read_csv(out/'climate/regional_ensemble_responses.csv')
    styles=getSampleStyleSheet();styles.add(ParagraphStyle(name='Body',fontName='Helvetica',fontSize=10,leading=14,spaceAfter=9))
    story=[Paragraph('Linear + MLP: matched four-model experiment',styles['Title']),
        Paragraph('11 original validation cases; frozen original bases; separately fitted linear correction. Active manuscript unchanged.',styles['Body'])]
    rows=[['Validation','Linear','Linear + MLP','Beta','Beta + MLP']]
    for p,l in [('random','Grouped random'),('spatial','Spatial'),('temporal_2011','Later years')]:
        rows.append([l,*[f'{_row(overall,protocol=p,metric="mae_days",family=f).value:.2f}' for f in FAMILIES]])
    table=Table(rows,colWidths=[110,70,95,70,95]);table.setStyle(TableStyle([
        ('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),('BACKGROUND',(0,0),(-1,0),colors.HexColor('#E7EFF2')),
        ('FONTSIZE',(0,0),(-1,-1),10),('BOTTOMPADDING',(0,0),(-1,-1),8),('TOPPADDING',(0,0),(-1,-1),8),
        ('LINEBELOW',(0,0),(-1,0),.6,colors.HexColor('#839BA7'))]))
    story += [Paragraph('Pooled mean absolute error (days)',styles['Heading2']),table,Spacer(1,10)]
    for p,l in [('spatial','Spatial'),('temporal_2011','Later-year')]:
        linear=_row(overall,protocol=p,metric='gain_days',family='linear');beta=_row(overall,protocol=p,metric='gain_days',family='beta')
        lp=_row(overall,protocol=p,metric='gain_percent',family='linear');bp=_row(overall,protocol=p,metric='gain_percent',family='beta')
        interaction=_row(overall,protocol=p,metric='gain_interaction_days',family='linear_minus_beta')
        story.append(Paragraph(f'{l} MLP gains: {linear.value:.2f} d ({lp.value:.1f}%) on linear versus {beta.value:.2f} d ({bp.value:.1f}%) on beta. '
            f'The additional gain on linear is {interaction.value:.2f} d; simultaneous 95% interval '
            f'{interaction.simultaneous_low:.2f} to {interaction.simultaneous_high:.2f} d.',styles['Body']))
    story.append(Paragraph('Heat exposure and regional development',styles['Heading2']))
    for p,l in [('spatial','Spatial'),('temporal_2011','Later-year')]:
        a=_row(heat,protocol=p,threshold_c=30,outcome='exposure',metric='gain_days',family='linear')
        b=_row(heat,protocol=p,threshold_c=30,outcome='exposure',metric='gain_days',family='beta')
        story.append(Paragraph(f'{l} recorded-window heat-exposure MAE reduction at daily Tmax &ge;30 &deg;C: {a.value:.2f} d '
            f'for linear + MLP, compared with {b.value:.2f} d for beta + MLP. Positive values improve accuracy. '
            'These equal-location results retain a different cohort from pooled phenology scores.',styles['Body']))
    q=future[future.en_zone.eq('all')&future.scenario.eq('ssp585')&future.threshold_c.eq(30)]
    values=', '.join(f'{NAMES[f]} {_row(q,family=f).future_exposure_d:.2f} d' for f in FAMILIES)
    story.append(Paragraph('European future heat exposure at daily Tmax &ge;30 &deg;C under SSP5-8.5: '+values+'. '
        f'All four use the same {int(q.sites.iloc[0]):,} complete locations and five GCMs.',styles['Body']))
    story.append(Paragraph('Interpretation and limits',styles['Heading2']))
    story.append(Paragraph('The observed result supports a larger correction benefit on the linear base in these models and validation settings. '
        'Corrected spatial scores are close; a confidence interval spanning zero is not an equivalence test. '
        'Historical gains and convergence do not establish a universally correct physiological response under warming. '
        'Native dated-event and assessment targets remain distinct. Inference conditions on fitted models; additional training seeds were not evaluated. '
        'Source, stage and heat-window comparisons are exploratory with pointwise intervals.',styles['Body']))
    for stem in ['trial_accuracy','trial_exposure']:
        story.extend([PageBreak(),Image(str(report/'figures'/(stem+'.png')),width=19/2.54*72,
            height=(19.5 if stem=='trial_accuracy' else 18.8)/2.54*72),Spacer(1,5),
            Paragraph((report/'figures'/(stem+'_caption.txt')).read_text(),styles['Body'])])
    target=report/'linear_mlp_results.pdf'
    SimpleDocTemplate(str(target),pagesize=A4,rightMargin=15,leftMargin=15,topMargin=20,bottomMargin=20).build(story)
    return target


def build_all(out=OUT):
    accuracy(out);exposure(out);return readout(out)


if __name__=='__main__':print(build_all())
