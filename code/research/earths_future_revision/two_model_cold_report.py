"""Rebuild the author-facing cold-response analysis with only two models."""
import json
import shutil
import textwrap
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.backends.backend_pdf import PdfPages
from plotting import common
from .figures import canvas,axis
from .nature_reference_style import apply,INK
from .two_model_config import ROOT,FAMILIES
from .two_model_cold_diagnostics import OUT,prepare,sha
from .two_model_cold_figures import create_figure

DESTINATION=ROOT/'outputs/low_temperature_residual_20261115'


def _one(frame,**criteria):
    q=frame
    for key,value in criteria.items(): q=q[q[key].eq(value)]
    if len(q)!=1: raise ValueError('Ambiguous diagnostic summary: '+str(criteria))
    return q.iloc[0]


def feature_figure(tables):
    with plt.rc_context(common.STYLE):
        height=12.5;fig=canvas(height)
        components=['baseline_dates','temperature_summaries','daylength_summaries',
                    'thermal_accumulation','ordering_projection']
        names=['Baseline dates','Temperature summaries','Daylength summaries',
               'Thermal accumulation','Ordering constraint']
        for col,(phase,group) in enumerate([('sowing_emergence','below10C'),('milk_maturity','below15C')]):
            ax=axis(fig,(5.2+7.5*col,2.5,4.9,7.8),height,'ab'[col])
            ax.axvline(0,color='#888888',lw=.8)
            for j,protocol in enumerate(('spatial','temporal_2011')):
                for i,component in enumerate(components):
                    r=_one(tables['temperature_pulse_feature_groups'],protocol=protocol,
                           phase=phase,group=group,component=component)
                    ax.errorbar(r.value,i+(j-.5)*.26,xerr=[[r.value-r.low],[r.high-r.value]],
                                fmt='o' if j==0 else 's',color=INK if j==0 else '#999999',
                                ms=4.5,capsize=2.4,lw=1.1)
            ax.set(yticks=range(5),yticklabels=names if col==0 else [],ylim=(4.6,-.6),
                   xlabel=('Emergence correction' if col==0 else 'Late-phase correction')+'\nresponse change (d)')
            ax.spines[['top','right']].set_visible(False)
            lo,hi=ax.get_xlim();ax.set_xticks([v for v in ax.get_xticks() if lo<=v<=hi])
            ax.xaxis.labelpad=8
        fig.legend(handles=[Line2D([],[],color=INK,marker='o',ls='',label='Spatial'),
                            Line2D([],[],color='#999999',marker='s',ls='',label='Later years')],
                   loc='upper center',bbox_to_anchor=(.62,.99),ncol=2,frameon=False)
        apply(fig);return fig


def build(destination=DESTINATION):
    t=prepare();destination=Path(destination)
    if (destination/'conditional_beta_alignment.csv').exists():
        archived=ROOT/'outputs/cold_mechanism_revision_20261115/superseded_analysis'
        archived.parent.mkdir(parents=True,exist_ok=True)
        if archived.exists(): raise ValueError('Existing superseded analysis would be overwritten')
        shutil.move(str(destination),str(archived))
    destination.mkdir(parents=True,exist_ok=True)
    for p in OUT.iterdir():
        if p.is_file(): shutil.copy2(p,destination/p.name)
    descriptions=[]
    for protocol,label in [('spatial','Spatial'),('temporal_2011','Later-year')]:
        cold=_one(t['grouped_results'],kind='phase',protocol=protocol,target='milk_maturity',group='below15C')
        tail=_one(t['winter_carryover_accounting'],protocol=protocol,group='cold',category='linear_next_year')
        early=_one(t['grouped_results'],kind='event',protocol=protocol,target='VE',group='below10C')
        pulse=[_one(t['temperature_pulse_summary'],protocol=protocol,phase='milk_maturity',
                    group='below15C',warming_c=2.,metric=model+'_duration_change_d') for model in ('linear','residual')]
        descriptions.append((label+' validation',
            f'In {int(cold.records):,} cool late-phase cases, duration MAE falls from {cold.linear_mae:.2f} to '
            f'{cold.residual_mae:.2f} d. Linear next-year maturity predictions account for {tail.sequence_percent:.1f}% '
            f'of these cases and {tail.share_of_phase_mae_gain_percent:.1f}% of their phase-error reduction. '
            f'Below 10°C during establishment, mean emergence bias changes from {early.linear_bias:+.2f} to '
            f'{early.residual_bias:+.2f} d. A +2°C late-period temperature replay changes phase duration by '
            f'{pulse[0].value:+.2f} d for linear and {pulse[1].value:+.2f} d for residual ML.'))
    paragraphs=[
        ('Interpretation','Residual ML moderates cold-temperature sensitivity and removes very long predicted late phases. '
         'It advances delayed emergence in severe cold and delays overly early emergence in milder conditions. '
         'Its corrected phase durations also have a narrower distribution than observed durations.'),
        *descriptions,
        ('Response pathways','Integrated-gradient checks link the attenuated response to changes in baseline-date, temperature-summary '
         'and daylength-summary inputs. The explicit accumulated-thermal-time feature contributes little along these perturbation paths. '
         'Ordering/clamping effects are kept separately so the contributions reconcile to the corrected response change.'),
        ('Scope','The analysis uses the linear thermal model and residual ML on paired finite DWD native dated events. '
         'The milk-to-maturity diagnostic occurs after the primary flowering-to-milk heat-exposure window and therefore does not directly '
         'attribute exposure-error gains. Temperature replay tests saved-model behavior; physiological rates were not measured. '
         'All results are post-fit exploratory diagnostics, with conditional whole-weather-cell intervals and no new phenology fitting.')
    ]
    with plt.rc_context(common.STYLE):
        summary=plt.figure(figsize=(8.27,11.69))
        summary.text(.08,.95,'Residual correction under cool conditions',fontsize=17,weight='bold',va='top')
        summary.text(.08,.91,'Linear thermal and Residual ML · two-model analysis',fontsize=11,color='#555555')
        y=.855
        for title,text in paragraphs:
            summary.text(.08,y,title,fontsize=11,weight='bold',va='top');y-=.028
            wrapped=textwrap.fill(text,width=96)
            summary.text(.08,y,wrapped,fontsize=10.2,va='top',linespacing=1.3)
            y-=len(wrapped.splitlines())*.018+.024
        if y<.06: raise ValueError('Diagnostic summary exceeds the report page')
    diagnostic=create_figure(t);features=feature_figure(t)
    for stem,fig in [('cold_response_diagnostics',diagnostic),('response_feature_paths',features)]:
        if fig._suptitle is not None or any(ax.get_title() or ax.get_title(loc='left') or ax.get_title(loc='right') for ax in fig.axes):
            raise ValueError('Diagnostic images must not have titles')
        fig.savefig(destination/(stem+'.png'),dpi=300,facecolor='white')
        fig.savefig(destination/(stem+'.pdf'),facecolor='white')
    with PdfPages(destination/'low_temperature_residual_analysis.pdf') as pdf:
        for fig in (summary,diagnostic,features): pdf.savefig(fig)
    (destination/'results_summary.txt').write_text('\n\n'.join(h+'\n'+p for h,p in paragraphs)+'\n')
    (destination/'scope.json').write_text(json.dumps(dict(complete=True,published_families=list(FAMILIES),
        figure_titles=False,panel_titles=False,source_evidence=str(OUT.relative_to(ROOT)),
        source_verification_sha256=sha(OUT/'verification.json')),indent=2)+'\n')
    plt.close('all')
    return destination/'low_temperature_residual_analysis.pdf'


if __name__=='__main__':
    print(build())
