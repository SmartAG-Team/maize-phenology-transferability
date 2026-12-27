"""Publication graphics for conditional stage-timing exposure accounting."""
from __future__ import annotations

import json
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.text import Text
import numpy as np
import pandas as pd

from plotting import common
from .timing_exposure import OUT

TIMING = '#257D83'
DURATION = '#D9854E'
ZONES = ['all', 'MDS', 'MDN', 'MDM', 'PAN', 'LUS', 'CON', 'ATC', 'ATN', 'NEM', 'ALS']


def _check_labels(fig):
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    labels=[(x.get_text(),x.get_window_extent(renderer)) for x in fig.findobj(Text)
        if x.get_visible() and x.get_text()]
    for i,(label,bounds) in enumerate(labels):
        for other,other_bounds in labels[i+1:]:
            if bounds.overlaps(other_bounds):
                raise AssertionError(('overlapping figure labels',label,other))


def _points(ax, summary, protocol, ensemble, *, offset=0, hollow=False):
    largest = getattr(ax, '_largest_contribution', 0.)
    for metric, color, shift in [('abs_timing', TIMING, -.16),
            ('abs_duration', DURATION, .16)]:
        q = summary[(summary.protocol == protocol) & (summary.threshold_c == 30) &
            (summary.ensemble == ensemble) & (summary.metric == metric)].set_index('en_zone').loc[ZONES]
        y = np.arange(len(ZONES)) + shift + offset
        ax.errorbar(q.value, y, xerr=np.array([q.value-q.low, q.high-q.value]),
            fmt='D' if hollow else 'o', color=color, ms=4.3,
            mfc='white' if hollow else color, mew=.9, capsize=2, lw=1)
        largest = max(largest, float(q.high.max()))
    ax.set(yticks=np.arange(len(ZONES)), yticklabels=['All' if x == 'all' else x for x in ZONES],
        ylim=(len(ZONES)-.4,-.6), xlabel='Mean absolute contribution (d)')
    ax._largest_contribution = largest
    upper = max(1., float(np.ceil(largest)))
    step=max(1,int(np.ceil(upper/4)))
    ax.set(xlim=(0,upper),xticks=np.arange(0,upper+.01,step))
    ax.grid(axis='x',color='#E1E7EB',lw=.6)
    ax.spines[['top','right']].set_visible(False)


def build_figures():
    from .figures import canvas, axis, export
    proof = json.loads((OUT/'verification.json').read_text())
    summary = pd.read_csv(OUT/'contribution_summary.csv')
    surfaces = pd.read_csv(OUT/'controlled_sensitivity.csv')
    weather = pd.read_csv(OUT/'example_weather.csv')
    windows = pd.read_csv(OUT/'example_windows.csv')
    inputs = [OUT/name for name in ['verification.json','contribution_summary.csv',
        'controlled_sensitivity.csv','example_weather.csv','example_windows.csv']]
    results=[]
    with plt.rc_context(common.STYLE):
        height = 19.4
        fig = canvas(height)
        top = axis(fig, (3.8,15.0,12.8,3.1),height,'a')
        baseline = windows.iloc[0]
        lo, hi = int(baseline.start_d)-10, int(windows.end_d.max())+10
        w = weather[weather.day_after_sowing.between(lo,hi)]
        top.plot(w.day_after_sowing,w.Tmax_C,color='#58717E',lw=1.4)
        top.axhline(30,color=DURATION,ls=(0,(4,3)),lw=1)
        top.fill_between(w.day_after_sowing,30,w.Tmax_C,where=w.Tmax_C.ge(30),
            color=DURATION,alpha=.3,interpolate=True)
        ticks=np.arange(np.ceil(lo/10)*10,hi+1,10)
        top.set(xlim=(lo,hi),xticks=ticks,ylabel='Daily Tmax (°C)')
        lower,upper=top.get_ylim()
        top.set_yticks(np.arange(np.ceil(lower/5)*5,np.floor(upper/5)*5+1,5))
        top.tick_params(axis='x',labelbottom=False)
        top.set_title('Recorded-window example · Mediterranean South',fontsize=12,pad=11)
        top.spines[['top','right']].set_visible(False)
        bars = axis(fig,(3.8,11.6,12.8,2.8),height,None)
        for i,row in windows.iterrows():
            y = 3-i
            bars.broken_barh([(row.start_d,row.duration_d)],(y-.18,.36),
                facecolors=TIMING,alpha=.22)
            for day,temp in zip(weather.day_after_sowing,weather.Tmax_C):
                a,b=max(day,row.start_d),min(day+1,row.end_d)
                if temp>=30 and b>a:
                    bars.broken_barh([(a,b-a)],(y-.18,.36),facecolors=DURATION)
            bars.plot([row.start_d,row.start_d],[y-.26,y+.26],color=TIMING,lw=1)
            bars.plot([row.end_d,row.end_d],[y-.26,y+.26],color=TIMING,lw=1)
            bars.text(hi+3,y,f'{row.exposure_d:.0f} d',ha='left',va='center')
        bars.set(xlim=(lo,hi),xticks=ticks,ylim=(-.6,3.6),yticks=[3,2,1,0],
            yticklabels=['Recorded','Timing +5 d','Duration +5 d','Both +5 d'],xlabel='Days after sowing')
        bars.spines[['top','right','left']].set_visible(False)
        bars.tick_params(axis='y',length=0,pad=8)
        fig.text(17.5/19,14.7/height,'Hot days',ha='center',va='center')
        fig.legend(handles=[Patch(facecolor=TIMING,alpha=.22,label='Stage window'),
            Patch(facecolor=DURATION,label='Tmax ≥30 °C')],
            loc='upper center',bbox_to_anchor=(.56,.525),ncol=2,frameon=False)

        heat = axis(fig,(1.85,2.15,5.7,5.9),height,'b')
        heat.texts[0].set_x(-.17)
        selected = surfaces[(surfaces.threshold_c==30)&surfaces.en_zone.eq('MDS')]
        grid = selected.pivot(index='duration_change_d',columns='start_shift_d',
            values='mean_absolute_change_d').sort_index().sort_index(axis=1)
        heat.imshow(grid,origin='lower',cmap='YlOrRd',vmin=0,vmax=float(grid.to_numpy().max()),aspect='auto')
        heat.set(xticks=range(5),xticklabels=grid.columns,
            yticks=range(5),yticklabels=grid.index,
            xlabel='Flowering-date shift (d)',ylabel='Duration change (d)')
        heat.set_title('Mediterranean South\n19 recorded locations',fontsize=12,pad=10)
        for r in range(5):
            for c in range(5):
                value=grid.iloc[r,c]
                heat.text(c,r,f'{value:.1f}',ha='center',va='center',
                    color='white' if value>grid.to_numpy().max()*.57 else '#243D4A')
        # Cells carry exact plotted values, so no extra colorbar is required.
        bar = axis(fig,(11.15,2.15,6.8,5.9),height,'c')
        bar.texts[0].set_x(-.12)
        _points(bar,summary,'model_spread','all_five')
        bar.set_title('Model disagreement\n4,521 locations',fontsize=12,pad=10)
        fig.legend(handles=[Line2D([],[],marker='o',ls='',color=TIMING,label='Flowering date'),
            Line2D([],[],marker='o',ls='',color=DURATION,label='Duration')],
            loc='lower center',bbox_to_anchor=(.74,.005),ncol=2,frameon=False)
        caption=(
            'Fig. 11. How stage timing and duration change heat-exposure predictions. '
            '(a) Actual daily weather and a recorded flowering-to-milk window at a Mediterranean South '
            'location in 2019. Delaying flowering by 5 d shifts a fixed-duration window; extending duration '
            'by 5 d adds days at its end. The example was selected by proximity to median recorded exposure '
            'and duration, without selecting on the size of either sensitivity. '
            '(b) Mean absolute exposure change in days at Tmax ≥30 °C under independent date shifts and '
            'duration changes. All 25 perturbations use the same 40 sequences at 19 recorded Mediterranean '
            'South locations; the full matched sensitivity cohort has 21,655 sequences at 1,953 locations. '
            'Perturbations are controlled sensitivities, not probabilities or assumed biological responses. '
            '(c) Mean absolute contributions of flowering-date and duration differences to exposure '
            'disagreement among all ten pairs of five model structures. Comparisons are averaged within '
            'sequence, then within observation location, and equally across locations. The 52,669 sequences '
            'and 4,521 locations are common to all pairs. Whiskers are pointwise 95% whole-weather-cell '
            'bootstrap intervals (2,000 resamples), conditional on saved predictions. Contributions can '
            'offset; their absolute magnitudes are not additive shares of variance or total uncertainty. '
            'Zone codes follow Fig. S2. The four-model disagreement sensitivity is reported in Section 3.4; '
            'recorded-window decompositions are in Fig. S18.')
        _check_labels(fig)
        results.append(export('fig11',fig,[('example_weather',weather),('example_windows',windows),
            ('controlled_sensitivity',surfaces),('contribution_summary',summary)],caption,
            [*inputs,__file__],panels=3,primary_threshold_c=30,all_text_collision_checked=True,
            interpretation='Conditional fixed-weather accounting, not a probabilistic uncertainty distribution'))

        height=19.6
        fig=canvas(height)
        for letter,protocol,y,title in [('a','spatial',11.2,'Spatial recorded windows'),
                ('b','temporal_2011',2.0,'Later-year recorded windows')]:
            ax=axis(fig,(3.0,y,14.6,6.4),height,letter)
            _points(ax,summary,protocol,'all_five',offset=-.04)
            _points(ax,summary,protocol,'without_linear',offset=.04,hollow=True)
            ax.set_title(title,fontsize=12,pad=8)
        fig.legend(handles=[Line2D([],[],marker='o',ls='',color=TIMING,label='Flowering date'),
            Line2D([],[],marker='o',ls='',color=DURATION,label='Duration'),
            Line2D([],[],marker='o',ls='',color='#58717E',label='5 models'),
            Line2D([],[],marker='D',mfc='white',ls='',color='#58717E',label='Without linear')],
            loc='upper center',bbox_to_anchor=(.53,1.0),ncol=4,frameon=False,
            columnspacing=.8,handletextpad=.4)
        caption=(
            'Fig. S18. Timing and duration contributions to recorded-window exposure error. '
            '(a) Spatial validation uses 22,887 recorded stage pairs; (b) later-year validation uses 7,593. '
            'Signed exposure error at Tmax ≥30 °C is decomposed symmetrically into flowering-date and '
            'duration contributions by evaluating both orders of boundary changes under identical weather. '
            'Points show mean absolute contributions, averaged first across models within a sequence, then '
            'across sequences within an observation location, and equally across locations. Filled circles '
            'include all five models; hollow diamonds omit linear thermal on exactly the same sequence '
            'support. Whiskers are pointwise 95% whole-weather-cell bootstrap intervals (2,000 resamples), '
            'conditional on saved predictions. Absolute contributions can offset in the signed total and '
            'do not partition variance. Recorded dates retain the source-specific biological qualifications '
            'in Section 2.2; this is recorded-window validation, not proof of equivalent biological onsets. '
            'All thresholds, geographic support and individual contributions are retained in the plotting '
            'workbook and numerical archive.')
        _check_labels(fig)
        results.append(export('figs18',fig,[('all_contributions',summary),
            ('eligibility',pd.read_csv(OUT/'recorded_window_eligibility.csv'))],caption,
            [*inputs,__file__],panels=2,primary_threshold_c=30,all_text_collision_checked=True))
    return results


if __name__=='__main__':
    print(json.dumps(build_figures(),indent=2))
