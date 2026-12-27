"""Distinct displays of evaluation composition and genuine source-weight refits."""
import numpy as np
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from plotting import common
from .source_balance_fit import DEST
from .figures import canvas,axis,clean,export,COLORS,NAMES,FAMILIES


METHODS=['record','source','location','zone_location','shared','DWD','C2D2']
LABELS=['Record','Equal source','Equal cell','Equal zone','Common strata','DWD','C2D2']


def evaluation_figure(outcome,stem):
    scores=pd.read_csv(DEST/'evaluation_scores.csv')
    policy='common_date' if outcome=='phenology' else 'common_recorded_window'
    q=scores[(scores.outcome==outcome)&(scores.error_policy==policy)
        &(scores.family=='residual_MLP')&(scores.metric=='mae_minus_beta_days')]
    if outcome=='exposure':q=q[q.threshold_c==30]
    q=q[q.method.isin(METHODS)&q.protocol.isin(['spatial','temporal_2011'])]
    height=16.8
    lo,hi=q.low.min(),q.high.max();pad=.08*(hi-lo)
    with plt.rc_context(common.STYLE):
        fig=canvas(height)
        for letter,protocol,bottom in [('a','spatial',9.6),('b','temporal_2011',1.5)]:
            ax=axis(fig,(4.7,bottom,13.4,5.8),height,letter)
            table=q[q.protocol==protocol].set_index('method').loc[METHODS]
            y=np.arange(len(METHODS))[::-1]
            ax.errorbar(table.value,y,xerr=np.vstack([table.value-table.low,table.high-table.value]),
                fmt='o',color=COLORS['residual_MLP'],capsize=3)
            ax.axvline(0,color='#657F8D',lw=.9)
            ax.set(yticks=y,yticklabels=LABELS,xlim=(lo-pad,hi+pad),ylim=(-.6,6.6),
                xlabel='MLP − beta '+('date MAE (d)' if outcome=='phenology' else 'exposure MAE (d)'))
            ax.set_xticks([v for v in ax.get_xticks() if lo-pad <= v <= hi+pad])
            clean(ax,'x')
        number=stem.removeprefix('figs')
        title='Source and composition sensitivity of recorded-date errors' if outcome=='phenology' else 'Source and composition sensitivity of heat-exposure errors'
        caption=(f'Fig. S{number}. {title}. '
            '(a) Buffered spatial validation and (b) the 2011 temporal holdout. Points show paired '
            'MLP-minus-beta MAE; negative values indicate lower MLP error. Record weighting gives each '
            'observation equal weight; equal-source weighting gives DWD and C2D2 one half each; '
            'equal-cell weighting gives each represented weather cell equal weight; equal-zone '
            'weighting averages equally over cells within zones and then represented zones. Common strata '
            'retain years shared by both sources and stage–zone combinations represented in both, '
            'with equal source–stratum masses and equal cells and observed years within each stratum. '
            'DWD and C2D2 retain their source-specific record means. Whiskers are pointwise 95% '
            'intervals from 2,000 shared whole-weather-cell exponential multiplier replicates, '
            'conditional on the original fits. Common-stratum results change both support and weights; '
            'record and equal-source scores on that identical restricted support accompany the plotting data. ')
        caption+=('Both sources use simulated arrival minus recorded date; original benchmark-operator scores '
            'are retained separately. Native biological definitions remain traceable.' if outcome=='phenology' else
            'Exposure counts days with Tmax ≥30 °C between recorded or simulated flowering-proxy and milk dates, '
            'with identical fractional-overlap integration for both sources. It does not estimate crop injury.')
        return export(stem,fig,[('displayed_contrasts',q),
            ('all_evaluation_scores',scores[scores.outcome==outcome]),
            ('support',pd.read_csv(DEST/'evaluation_support.csv'))],caption,
            [DEST/'evaluation_scores.csv',DEST/'evaluation_support.csv',DEST/'evaluation_complete.json',Path(__file__)])


def refit_figure():
    scores=pd.read_csv(DEST/'refit_scores.csv')
    q=scores[(scores.method=='source')&(scores.metric=='mae_days')]
    height=15.4
    with plt.rc_context(common.STYLE):
        fig=canvas(height)
        for letter,protocol,bottom in [('a','spatial',8.8),('b','temporal_2011',1.7)]:
            ax=axis(fig,(2.4,bottom,15.7,4.9),height,letter)
            for family in FAMILIES:
                table=q[(q.protocol==protocol)&(q.family==family)].sort_values('dwd_mass')
                ax.errorbar(table.dwd_mass*100,table.value,
                    yerr=np.vstack([table.value-table.low,table.high-table.value]),
                    fmt='o-',color=COLORS[family],capsize=3)
            ax.set(xticks=[25,50,75],xticklabels=['25:75','50:50','75:25'],
                xlabel='DWD:C2D2 calibration weight',ylabel='Equal-source date MAE (d)')
            clean(ax)
        handles=[Line2D([],[],marker='o',lw=1,color=COLORS[f],label=NAMES[f]) for f in FAMILIES]
        fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.54,.995),
            ncol=3,frameon=False,columnspacing=1.0,handletextpad=.4)
        caption=('Fig. S17. Genuine source-weight calibration sensitivity. '
            '(a) Five-fold buffered spatial validation and (b) the 2011 temporal holdout. '
            'All five families are independently refitted at each declared DWD:C2D2 source mass. '
            'Both sources use the same recorded-date loss and the same stage/location/year/record '
            'hierarchy within each source. Original outer groups, source-only tuning, nested beta '
            'teachers and temporal weather prefixes are retained. The initial 320-update budget '
            'uses the existing calibration-only extension rule. Evaluation always gives the two '
            'sources equal mass and uses identical records finite under every family and source '
            'weight. Whiskers are pointwise 95% shared whole-weather-cell multiplier intervals '
            'conditional on each fit; they do not include retraining uncertainty. All evaluated '
            'weights, model selections, availability and paired weight contrasts accompany the data. '
            'These new fits do not replace the original SSP phenology parameters.')
        return export('figs17',fig,[('displayed_MAE',q),('all_refit_scores',scores),
            ('paired_weight_changes',pd.read_csv(DEST/'refit_weight_contrasts.csv')),
            ('availability',pd.read_csv(DEST/'refit_availability.csv'))],caption,
            [DEST/'refit_scores.csv',DEST/'refit_weight_contrasts.csv',DEST/'refit_complete.json',Path(__file__)])


def build_all():
    return [evaluation_figure('phenology','figs15'),evaluation_figure('exposure','figs16'),refit_figure()]
