"""Native-size SSP ensemble responses with individual climate-model outcomes."""

from data_paths import release_directory, resolve_legacy_path

from simulation.provenance import verify_recorded_hash

from pathlib import Path

import json

import numpy as np

import pandas as pd

import matplotlib.pyplot as plt

from matplotlib.lines import Line2D

from matplotlib.ticker import MaxNLocator

from .data import BASE

from .ssp_climate import OUT, MODELS, SCENARIOS

from .published_models import FAMILIES

from .figures import NAMES, COLORS, new_figure, axis, finish, common

def build(base=BASE,out=OUT):
    from .published_models import configure
    configure()
    from .figures import finish
    base,out=release_directory(base),resolve_legacy_path(out)
    proof=json.loads((out/'results_verification.json').read_text())
    for name,digest in proof['results_sha256'].items():
        if not verify_recorded_hash(out / name, digest):raise ValueError('SSP numerical output changed: '+name)
    summary=pd.read_csv(out/'ensemble_responses.csv')
    detailed=pd.read_csv(out/'gcm_responses.csv')
    summary=summary[summary.en_zone.eq('all')&summary.family.isin(FAMILIES)];detailed=detailed[detailed.en_zone.eq('all')&detailed.family.isin(FAMILIES)]
    rows=[];points=[]
    with plt.rc_context(common.STYLE):
        height=17.9;fig=new_figure(height)
        handles=[Line2D([],[],color='#45545C',marker='o',mfc='#45545C',lw=0,label='SSP2-4.5'),
                 Line2D([],[],color='#45545C',marker='s',mfc='white',lw=0,label='SSP5-8.5')]
        fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.54,.995),frameon=False,ncol=2,columnspacing=2)
        for letter,metric,bottom,ylabel in [('a','R6_date_change',10.1,'Change in R6 date (d)'),
                                          ('b','VT_R6_duration_change',2.3,'Change in VT–R6 duration (d)')]:
            ax=axis(fig,2.3,bottom,16.2,5.9,height,letter)
            ax.axhline(0,color='#66757E',lw=.9,zorder=1);ax.grid(axis='y',color='#E2E7EA',lw=.6)
            for fi,family in enumerate(FAMILIES):
                for si,scenario in enumerate(SCENARIOS):
                    x=fi+(-.20 if si==0 else .20)
                    one=summary[summary.family.eq(family)&summary.scenario.eq(scenario)&summary.metric.eq(metric)].iloc[0]
                    g=detailed[detailed.family.eq(family)&detailed.scenario.eq(scenario)&detailed.metric.eq(metric)].set_index('gcm').loc[list(MODELS)]
                    color=COLORS[family]
                    ax.plot([x,x],[one.minimum,one.maximum],color=color,lw=1.3,zorder=2)
                    ax.plot([x-.075,x+.075],[one.minimum,one.minimum],color=color,lw=1.1)
                    ax.plot([x-.075,x+.075],[one.maximum,one.maximum],color=color,lw=1.1)
                    for gi,(gcm,row) in enumerate(g.iterrows()):
                        px=x+np.linspace(-.09,.09,len(MODELS))[gi]
                        ax.plot(px,row.value,marker='o' if si==0 else 's',ms=4.2,color=color,
                                mfc=color if si==0 else 'white',mew=.9,zorder=3,alpha=.80)
                        points.append(dict(panel=f'({letter})',gcm=gcm,scenario=scenario,family=family,
                                           metric=metric,value=row.value,x=px,unit='d'))
                    ax.plot([x-.12,x+.12],[one.value,one.value],color='#202C33',lw=2.0,zorder=4)
                    rows.append(dict(one,panel=f'({letter})',x=x))
            q=summary[summary.metric.eq(metric)]
            low=min(q.minimum.min(),0);high=max(q.maximum.max(),0);span=max(high-low,1)
            ax.set(ylim=(low-.12*span,high+.10*span),xlim=(-.6,len(FAMILIES)-.4),ylabel=ylabel,
                   xticks=range(len(FAMILIES)),xticklabels=[NAMES[f].replace(' thermal','\nthermal') for f in FAMILIES])
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5));ax.tick_params(axis='x',length=0,pad=7)
            ax.spines['top'].set_visible(False);ax.spines['right'].set_visible(False)
        caption=(
            'Fig. 15. Phenological responses to SSP climate scenarios. '
            '(a) Change in simulated R6 date and (b) change in simulated VT–R6 duration for 2041–2060 relative to 1995–2014. '
            'Circles denote SSP2-4.5 and squares SSP5-8.5. Symbols show five individual climate-model responses; '
            'black marks indicate their mean and vertical lines their range, not confidence limits. '
            f'Responses average the same {proof["complete_sites"]:,} locations with complete VT and R6 predictions across all years and model combinations. '
            'Locations and climate models receive equal weight. Sowing dates, historical reference-climate predictors and fitted parameters remain fixed. '
            'Negative values indicate earlier maturity or shorter duration. Prediction availability and sensitivity analyses are documented in Section S11.')
        return finish(base,'fig15',fig,[('plotted_ensemble',pd.DataFrame(rows)),('individual_GCMs',pd.DataFrame(points)),
             ('regional_responses',pd.read_csv(out/'gcm_responses.csv')),('prediction_availability',pd.read_csv(out/'prediction_availability.csv')),
             ('zone_coverage',pd.read_csv(out/'zone_coverage.csv')),('climate_means',pd.read_csv(out/'climate_summary.csv')),
             ('same_year_sensitivity',pd.read_csv(out/'same_year_sensitivity.csv'))],caption,
             [out/'ensemble_responses.csv',out/'gcm_responses.csv',out/'prediction_availability.csv',out/'zone_coverage.csv',
              out/'climate_summary.csv',out/'same_year_sensitivity.csv',Path(__file__)],
             climate_models=list(MODELS),scenarios=list(SCENARIOS),baseline_period=[1995,2014],future_period=[2041,2060],
             ensemble_interval='Minimum to maximum across five GCMs; not a confidence interval')

if __name__=='__main__':build()
