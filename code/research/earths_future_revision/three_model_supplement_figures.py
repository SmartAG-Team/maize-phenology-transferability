"""Question-specific supplementary graphics from frozen numerical evidence.

No fitting or resampling. Location distributions use the very same local means
that underlie the saved equal-location MAEs, checked numerically on every run.
"""
from __future__ import annotations

import json
from pathlib import Path
from .three_model_export import finish

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd

from plotting import common
from data_paths import dataset_file
from research.iowa_beta_qc.data import BASE
from .figures import canvas,axis
from .three_model_config import EVIDENCE,PUBLICATION,FAMILIES as SELECTED,NAMES,OUT as REVISION_OUT
FAMILIES=list(SELECTED)
from .timing_exposure_figures import _check_labels
from .window_prediction_figure import window_discrepancies
from .concise_supplement_figures import (
    select_accounting as original_select_accounting, select_composition, ZONES, METHODS, METHOD_LABELS)

OUT = REVISION_OUT / 'historical'

def select_accounting(summary,ensemble='three_models'):
    return original_select_accounting(summary,ensemble)
INK = '#314854'
PROTOCOLS = [('spatial', 'Spatial', '#257D83', 'o'),
             ('temporal_2011', 'Later years', '#A65381', 's')]


def _clean(ax, grid='y'):
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis=grid, color='#E1E7EB', lw=.6)


def _finish(stem, fig, tables, caption, inputs, **extra):
    _check_labels(fig)
    return finish(PUBLICATION, stem, fig, tables, caption,
        inputs=[Path(__file__), *inputs], extra=dict(
            all_text_collision_checked=True, new_fits=False, new_resampling=False,
            visual_revision='Three-model supplement, 2026-11-12',
            model_colors={f:common.MODEL_COLORS[f] for f in FAMILIES}, **extra))


def location_errors():
    local=pd.read_csv(OUT/'location_absolute_errors.csv.gz')
    scores=pd.read_csv(OUT/'window_prediction_scores.csv')
    assert set(local.family)==set(FAMILIES)
    means=local.groupby(['protocol','family'])[['flowering','milk','duration']].mean()
    for r in scores.itertuples():
        assert np.isclose(means.loc[(r.protocol,r.family),r.metric],r.value,atol=1e-12,rtol=0)
    return local,scores,[OUT/'verification.json']


def build_windows(stem='figs2'):
    local, scores, inputs = location_errors()
    height = 20.5
    with plt.rc_context(common.STYLE):
        fig = canvas(height)
        for panel, (metric, title, bottom) in enumerate([
                ('flowering', 'Flowering-date discrepancy', 14.1),
                ('milk', 'Milk-date discrepancy', 8.0),
                ('duration', 'Duration discrepancy', 1.9)]):
            ax = axis(fig, (2.05, bottom, 16.25, 4.0), height, 'abc'[panel])
            for j, family in enumerate(FAMILIES):
                color = common.MODEL_COLORS[family]
                for protocol, _, _, marker in PROTOCOLS:
                    side = -1 if protocol == 'spatial' else 1
                    values = local[local.family.eq(family) & local.protocol.eq(protocol)][metric].to_numpy()
                    parts = ax.violinplot([np.log1p(values)], positions=[j], widths=.78,
                        showmeans=False, showmedians=False, showextrema=False, points=160)
                    body = parts['bodies'][0]
                    for path in body.get_paths():
                        v = path.vertices
                        v[:, 0] = np.minimum(v[:, 0], j) if side == -1 else np.maximum(v[:, 0], j)
                    body.set(facecolor=color, edgecolor=color,
                             alpha=.34 if side == -1 else .14, linewidth=.8)
                    if side == 1:
                        body.set_hatch('///')
                    row = scores[scores.protocol.eq(protocol) & scores.family.eq(family) & scores.metric.eq(metric)].iloc[0]
                    mean, low, high = np.log1p([row.value, row.low, row.high])
                    ax.errorbar(j + side*.115, mean,
                        yerr=[[mean-low], [high-mean]], fmt=marker,
                        color=INK, mfc=INK if side == -1 else 'white', ms=4.5, capsize=3, lw=1.2, zorder=4)
            upper = float(np.ceil(local[metric].max()/10)*10)
            ticks = np.array([0, 1, 3, 10, 30, 100, 300])
            ticks = ticks[ticks <= upper]
            ax.set(xlim=(-.55, len(FAMILIES)-.45), ylim=(0, np.log1p(upper)), xticks=range(len(FAMILIES)),
                xticklabels=[NAMES[f].replace(' thermal', '\nthermal') for f in FAMILIES],
                yticks=np.log1p(ticks), yticklabels=[str(v) for v in ticks],
                ylabel='Absolute error (d)')
            ax.set_title(title, fontsize=12, pad=12)
            ax.tick_params(axis='x', length=0)
            _clean(ax)
        fig.legend(handles=[
            Line2D([], [], marker='o', color=INK, ls='', label='Left: spatial'),
            Line2D([], [], marker='s', color=INK, mfc='white', ls='', label='Right: later years')],
            loc='upper center', bbox_to_anchor=(.54, .995), ncol=2, frameon=False)
        fig.text(.54, .935, 'Vertical spacing: log(1 + error)', ha='center', fontsize=12, color=INK)
        caption = ('Fig. S2. Distribution of recorded-window errors across observation locations. '
            '(a) Flowering-proxy date, (b) milk date and (c) flowering-to-milk duration. '
            'Split violins show kernel-smoothed distributions of observation-location mean absolute '
            'errors: spatial validation on the left and the later-year test on the right (hatched). '
            'Widths are normalized separately for every half and do not encode sample size; tails '
            'end at the observed extrema. Points and whiskers retain the original equal-location '
            'MAE and pointwise 95% whole-weather-cell bootstrap intervals (2,000 resamples), '
            'conditional on saved fits. Every displayed mean is checked against the frozen score. '
            'All three models share 22,887 spatial sequences at 1,978 observation locations, and '
            '7,593 later-year sequences at 1,193 locations. The violins describe location means, '
            'rather than individual record errors or uncertainty about the overall mean. '
            'Validation populations differ; their contrast does not isolate time or warming. '
            'Recorded endpoints retain source-native biological qualifications (Section 2.2). '
            'Vertical axes use log(1 + error) spacing, with ticks labelled in days; kernel '
            'densities are calculated on that transformed scale. Axis ranges differ across '
            'panels; all tails are displayed without trimming.')
        return _finish(stem, fig, [('frozen_mean_and_CI', scores), ('location_absolute_errors', local)],
                       caption, inputs, panels=3, distribution='Location mean absolute error; normalized half violins')


def build_exposure(stem='figs3'):
    path = OUT / 'native_exposure_scores.csv'
    scores = pd.read_csv(path)
    shown = scores[scores.threshold_c.eq(30)].copy()
    height = 12.0
    with plt.rc_context(common.STYLE):
        fig = canvas(height)
        for i, (protocol, label, _, marker) in enumerate(PROTOCOLS):
            ax = axis(fig, (2.0+i*8.65, 2.0, 7.55, 6.65), height, 'ab'[i])
            for family in FAMILIES:
                q = shown[shown.protocol.eq(protocol) & shown.family.eq(family)].set_index('metric')
                x, y = q.loc['mae_days'], q.loc['bias_days']
                ax.errorbar(x.value, y.value,
                    xerr=[[x.value-x.low], [x.high-x.value]],
                    yerr=[[y.value-y.low], [y.high-y.value]], fmt=marker,
                    color=common.MODEL_COLORS[family], ms=6, capsize=3, lw=1.1,
                    mfc=common.MODEL_COLORS[family] if i == 0 else 'white')
            ax.axhline(0, color=INK, lw=.8, ls='--')
            ax.set(xlim=(.59, 1.24), ylim=(-.52, .28), xticks=[.6,.8,1.,1.2],
                   yticks=[-.4,-.2,0,.2], xlabel='Exposure MAE (d)', ylabel='Exposure bias (d)' if i == 0 else '')
            ax.set_title(label+' validation', fontsize=12, pad=14)
            _clean(ax, 'both')
        fig.legend(handles=[Line2D([], [], marker='o', color=common.MODEL_COLORS[f],
            ls='', label=NAMES[f]) for f in FAMILIES], loc='upper center',
            bbox_to_anchor=(.53,.995), ncol=3, frameon=False, columnspacing=1.)
        caption = ('Fig. S3. Joint view of absolute error and signed bias in historical heat exposure. '
            '(a) Spatial and (b) later-year validation against pooled DWD/C2D2 recorded flowering-proxy '
            'and milk dates, at daily Tmax ≥30 °C. Horizontal position gives exposure MAE and vertical '
            'position gives signed bias; positive bias means excess simulated exposure. The dashed '
            'line indicates zero bias. Cross whiskers show the original marginal pointwise 95% '
            'whole-weather-cell bootstrap intervals (2,000 resamples), conditional on saved fits; '
            'they are not joint confidence regions or tests of differences between models. The '
            'original equal-record estimates and common sequence support are unchanged. Spatial and '
            'later-year cohorts differ and are not a paired warming experiment. Both sources '
            'receive identical date treatment, retaining their native biological qualifications. '
            'Exposure measures fractional hot-day overlap under identical weather, not crop injury. '
            'All estimates, support counts and 25/35 °C sensitivities accompany the workbook.')
        return _finish(stem, fig, [('displayed_marginal_scores', shown), ('all_thresholds', scores),
            ('paired_contrasts', pd.read_csv(EVIDENCE/'observations/native_exposure_paired.csv').query('family in @FAMILIES'))],
            caption, [path, EVIDENCE/'observations/summary.json'], panels=2,
            uncertainty='Marginal intervals on MAE and bias; no joint confidence region')


def build_accounting(stem='figs4'):
    path = OUT / 'contribution_summary.csv'
    summary = pd.read_csv(path)
    shown = select_accounting(summary)
    height = 18.6
    cohorts = [('model_spread','Model disagreement'), ('spatial','Spatial windows'),
               ('temporal_2011','Later-year windows')]
    columns = [(p, m) for p, _ in cohorts for m in ['abs_timing','abs_duration']]
    rows = shown.set_index(['en_zone', 'protocol', 'metric'])
    values = np.array([[rows.loc[(z,p,m),'value'] for p,m in columns] for z in ZONES])
    with plt.rc_context(common.STYLE):
        fig = canvas(height)
        ax = axis(fig, (1.75, 3.1, 16.55, 12.7), height, None)
        ax.imshow(values, cmap='YlGnBu', vmin=0, vmax=8, aspect='auto', interpolation='nearest')
        for y, z in enumerate(ZONES):
            for x, (p,m) in enumerate(columns):
                r = rows.loc[(z,p,m)]
                color = 'white' if r.value > 4.5 else INK
                ax.text(x, y, f'{r.value:.2f}\n[{r.low:.2f}, {r.high:.2f}]',
                        ha='center', va='center', color=color, fontsize=12, linespacing=1.25)
        ax.set(xticks=range(6), xticklabels=['Date','Duration']*3,
            yticks=range(11), yticklabels=['All' if z=='all' else 'NEM†' if z=='NEM' else z for z in ZONES])
        ax.tick_params(length=0, pad=7)
        for i, (_, label) in enumerate(cohorts):
            ax.text((2*i+1)/6, 1.045, label, transform=ax.transAxes, ha='center', va='bottom', fontsize=12)
        for x in [1.5,3.5]: ax.axvline(x, color='white', lw=4)
        for y in [.5]: ax.axhline(y, color='white', lw=2)
        ax.set_xticks(np.arange(-.5,6,1), minor=True)
        ax.set_yticks(np.arange(-.5,11,1), minor=True)
        ax.grid(which='minor', color='white', lw=.7)
        ax.tick_params(which='minor', length=0)
        cbax = fig.add_axes([4/19, 1.35/height, 11/19, .38/height])
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0,8),cmap='YlGnBu'), cax=cbax, orientation='horizontal')
        cb.set_ticks([0,2,4,6,8]);cb.set_label('Mean absolute contribution (d)', fontsize=12)
        caption = ('Fig. S4. Regional matrix of flowering-date and duration contributions to '
            'historical heat-exposure differences at daily Tmax ≥30 °C. Colour and the first '
            'number encode the same mean absolute contribution (days); brackets give recalculated '
            'pointwise 95% whole-weather-cell bootstrap intervals (2,000 resamples). Date and '
            'duration columns share one absolute colour scale across all three populations. '
            'Model disagreement averages all three pairs of three models on 52,669 sequences at '
            '4,521 observation locations (4,276 weather cells); spatial and later-year columns '
            'compare each model with recorded windows on 22,887/7,593 sequences at 1,978/1,193 '
            'locations (1,955/1,181 cells). Comparisons are averaged within sequence, then sequences '
            'within observation location, then locations equally. Signed differences are split '
            'symmetrically over both orders of changing flowering date and duration under identical '
            'weather, conditional on saved fits. These populations differ; model disagreement has '
            'no observed-exposure reference. †NEM recorded-window estimates have only three spatial '
            'and two later-year locations. Separate component intervals do not test their difference. '
            'Absolute components may offset in the signed total and are not additive variance shares. '
            'Full-precision estimates, beta–MLP pair results on identical support and all thresholds '
            'are in the workbook. Zone codes are defined in Table S2; exposure is not crop injury.')
        return _finish(stem, fig, [('displayed_contributions',shown),
            ('beta_pair',select_accounting(summary,'beta_pair')),('all_thresholds',summary)],
            caption,[path,OUT/'verification.json'],panels=1,
            interval_text='Point estimates and interval endpoints to 2 decimals; full precision in workbook')


def build_composition(stem='figs5'):
    path = OUT / 'evaluation_scores.csv'
    scores = pd.read_csv(path)
    shown = select_composition(scores)
    height = 15.5
    with plt.rc_context(common.STYLE):
        fig = canvas(height)
        for i,(outcome,title,bottom,limits,ticks) in enumerate([
                ('phenology','Recorded-date error',9.0,(-2.1,1.05),[-2,-1,0,1]),
                ('exposure','Heat-exposure error',2.4,(-.65,1.15),[-.5,0,.5,1.])]):
            ax = axis(fig,(2.2,bottom,16.1,3.9),height,'ab'[i])
            ax.axhspan(limits[0],0,color='#EDF4F5',zorder=0)
            ax.axhline(0,color=INK,lw=.85)
            for protocol,_,color,marker in PROTOCOLS:
                q=shown[shown.outcome.eq(outcome)&shown.protocol.eq(protocol)].set_index('method').loc[METHODS]
                offset=-.06 if protocol=='spatial' else .06
                # Connect only the four weighting policies on unrestricted support.
                ax.plot(np.arange(4)+offset,q.value.iloc[:4],color=color,lw=1)
                ax.errorbar(np.arange(7)+offset,q.value,
                    yerr=np.vstack([q.value-q.low,q.high-q.value]),fmt=marker,
                    color=color,ms=5,capsize=3,lw=1.1,
                    mfc=color if protocol=='spatial' else 'white')
            for x in [3.5,4.5]:ax.axvline(x,color='#AEBBC2',ls=':',lw=.9)
            ax.set(xlim=(-.5,6.5),ylim=limits,yticks=ticks,xticks=range(7),
                xticklabels=['Record','Equal\nsource','Equal\ncell','Equal\nzone','Common\nstrata','DWD','C2D2'],
                ylabel='(Beta + MLP) − beta MAE (d)')
            ax.set_title(title,fontsize=12,pad=13)
            ax.tick_params(axis='x',length=0,pad=7)
            _clean(ax)
        fig.legend(handles=[Line2D([],[],marker=m,color=c,mfc=c if p=='spatial' else 'white',
            label=t) for p,t,c,m in PROTOCOLS],loc='upper center',bbox_to_anchor=(.54,.995),ncol=2,frameon=False)
        caption = ('Fig. S5. Sensitivity profiles of the beta + MLP versus beta comparison to evaluation policy. '
            '(a) Recorded-date MAE and (b) recorded-window heat-exposure MAE at daily Tmax ≥30 °C. '
            'Negative contrasts (shaded) favour beta + MLP. Symbols and whiskers retain the original '
            'paired contrasts and pointwise 95% intervals from 2,000 shared whole-weather-cell '
            'exponential multiplier draws, conditional on saved fits. Lines guide the eye only '
            'across four categorical weighting policies on unrestricted support; they imply no '
            'continuous policy scale or paired spatial-to-later-year transition. Record weights '
            'records equally; Equal source gives each source half the mass; Equal cell weights '
            'weather cells equally; Equal zone balances represented zones after equal cells within '
            'zones. Common strata changes both support and weighting by restricting shared '
            'years and stage–zone strata for dates, or shared years and zones for exposure, then '
            'balancing sources, strata, cells and years. Dotted separators distinguish this '
            'restriction and the two source-specific record means. Source-native biological '
            'criteria remain distinct. Date and exposure panels have different cohorts and '
            'vertical scales; they do not quantify a same-window accuracy–exposure trade-off. '
            'These post-fit evaluation policies are not refits. Same-support reference scores, '
            'full evaluation scores and support counts accompany the workbook.')
        return _finish(stem,fig,[('displayed_contrasts',shown),('all_evaluation_scores',scores),
            ('same_support_reference',pd.read_csv(OUT/'composition_same_support.csv')),
            ('evaluation_support',pd.read_csv(OUT/'evaluation_support.csv'))],
            caption,[path,EVIDENCE/'source_balance/evaluation_complete.json'],panels=2)


def build_spatial(stem='figs1'):
    from matplotlib.ticker import MaxNLocator
    from .regional_statistics import METHODS as BLOCK_METHODS
    from .three_model_config import COMPARATORS
    data=pd.read_csv(OUT/'regional_interactions.csv');families=list(COMPARATORS)
    method_names=['Weather cells','50 km · origin 0','50 km · origin 25','100 km · origin 0','100 km · origin 50']
    colors=['#263C46','#0072B2','#56B4E9','#D55E00','#E69F00'];height=13.4;plotted=[]
    with plt.rc_context(common.STYLE):
        fig=canvas(height)
        for c,(metric,title) in enumerate([('start_d','Flowering date'),('duration_d','Duration')]):
            ax=axis(fig,(3.5+c*8.0,2.0,6.9,7.6),height,'ab'[c])
            ax.axvline(0,color='#84949D',lw=.9,ls='--')
            for j,(method,_,_) in enumerate(BLOCK_METHODS):
                q=data[data.method.eq(method)&data.en_zone.eq('MDS')&data.metric.eq(metric)].set_index('family').loc[families]
                y=np.arange(len(families))+(j-2)*.13
                ax.errorbar(q.value,y,xerr=np.vstack([q.value-q.low,q.high-q.value]),fmt='o',ms=3.5,
                    capsize=2,lw=.9,color=colors[j]);plotted.append(q.reset_index().assign(panel='ab'[c]))
            shown=data[data.en_zone.eq('MDS')&data.metric.eq(metric)]
            lo=np.floor(shown.low.min()/5)*5;hi=np.ceil(shown.high.max()/5)*5
            ticks=MaxNLocator(nbins=4,integer=True).tick_values(lo,hi)
            ax.set_xlim(lo,hi);ax.set_xticks(ticks[(ticks>=lo)&(ticks<=hi)])
            ax.set(yticks=range(len(families)),yticklabels=[NAMES[f] for f in families] if c==0 else [],
                ylim=(len(families)-.4,-.6),xlabel='Regional interaction (d)')
            ax.set_title(title,fontsize=12,pad=13);ax.tick_params(axis='y',length=0);_clean(ax,grid='x')
        fig.legend(handles=[Line2D([],[],marker='o',ls='',color=color,label=label) for color,label in zip(colors,method_names)],
            loc='upper center',bbox_to_anchor=(.55,.995),ncol=2,frameon=False,columnspacing=1.)
        caption=('Fig. S1. Sensitivity of regional interactions to spatial resampling. Each point is '
            'the Mediterranean South model-minus-beta effect minus the corresponding Atlantic Central '
            'effect, for (a) flowering date and (b) duration. Bands are recalculated simultaneous 95% intervals '
            'across 54 declared regional interactions for linear thermal and beta + MLP relative to beta. '
            'The same point estimates and observation locations are retained under whole-weather-cell '
            'multipliers and 50/100 km EPSG:3035 blocks at two diagonal grid origins; origin offsets are '
            'in kilometres. Each weather cell remains intact. These alternative blocks assess sensitivity '
            'to neighboring-cell dependence; they do not estimate an independence distance. The complete '
            'regional effects (60-contrast family), interactions, block counts and intervals accompany the workbook.')
        return _finish(stem,fig,[('plotted_interactions',pd.concat(plotted)),
            ('all_interactions',data),('all_regional_effects',pd.read_csv(OUT/'regional_effects.csv'))],caption,
            [OUT/'verification.json',OUT/'regional_interactions.csv'],simultaneous_family=54,panels=2)


def build_all():
    return [build_spatial(),build_windows(),build_exposure(),build_accounting(),build_composition()]
