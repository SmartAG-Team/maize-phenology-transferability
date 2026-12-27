"""Question-specific supplementary graphics from frozen numerical evidence.

No fitting or resampling. Location distributions use the very same local means
that underlie the saved equal-location MAEs, checked numerically on every run.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd

from plotting import common
from data_paths import dataset_file
from research.iowa_beta_qc.data import BASE
from .figures import EVIDENCE, PUBLICATION, FAMILIES, NAMES, canvas, axis
from .timing_exposure_figures import _check_labels
from .window_prediction_figure import window_discrepancies
from .concise_supplement_figures import (
    select_accounting, select_composition, ZONES, METHODS, METHOD_LABELS)

OUT = EVIDENCE / 'supplement_visuals'
INK = '#314854'
PROTOCOLS = [('spatial', 'Spatial', '#257D83', 'o'),
             ('temporal_2011', 'Later years', '#A65381', 's')]


def _clean(ax, grid='y'):
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis=grid, color='#E1E7EB', lw=.6)


def _finish(stem, fig, tables, caption, inputs, **extra):
    _check_labels(fig)
    return common._finish(PUBLICATION, stem, fig, tables, caption,
        inputs=[Path(__file__), *inputs], extra=dict(
            all_text_collision_checked=True, new_fits=False, new_resampling=False,
            visual_revision='Question-specific supplement, 2026-11-11', **extra))


def location_errors():
    """Descriptive distribution, preserving the original location/sequence grain."""
    OUT.mkdir(exist_ok=True)
    record_path = EVIDENCE / 'timing_exposure/recorded_window_contributions.csv.gz'
    score_path = EVIDENCE / 'timing_exposure/window_prediction_scores.csv'
    unit_path = dataset_file(BASE, 'units.csv.gz')
    records = pd.read_csv(record_path,
        usecols=['u', 'protocol', 'threshold_c', 'family1', 's0', 'd0', 's1', 'd1'])
    records = records[records.threshold_c.eq(30)].copy()
    assert not records.duplicated(['u', 'protocol', 'family1']).any()
    assert records.groupby(['protocol', 'u']).family1.nunique().eq(5).all()
    units = pd.read_csv(unit_path, usecols=['u', 'source', 'latitude', 'longitude', 'weather_cell'])
    units['location_id'] = [f'{s}:{lat:.6f}:{lon:.6f}' for s, lat, lon in
        units[['source', 'latitude', 'longitude']].itertuples(index=False, name=None)]
    records = records.merge(units[['u', 'location_id', 'weather_cell']], on='u',
                            how='left', validate='many_to_one')
    assert records.location_id.notna().all()
    for metric, values in window_discrepancies(
            records.s0, records.d0, records.s1, records.d1).items():
        records[metric] = abs(values)
    local = records.groupby(['protocol', 'family1', 'location_id', 'weather_cell'])[
        ['flowering', 'milk', 'duration']].mean().reset_index().rename(columns={'family1': 'family'})
    scores = pd.read_csv(score_path)
    means = local.groupby(['protocol', 'family'])[['flowering', 'milk', 'duration']].mean()
    for row in scores.itertuples():
        assert np.isclose(means.loc[(row.protocol, row.family), row.metric], row.value,
                          atol=1e-12, rtol=0), row
        assert len(local[local.protocol.eq(row.protocol) & local.family.eq(row.family)]) == row.observation_locations
    target = OUT / 'location_absolute_errors.csv.gz'
    local.to_csv(target, index=False, compression={'method': 'gzip', 'mtime': 0})
    inputs = [record_path, score_path, unit_path, Path(__file__)]
    proof = dict(complete=True, mean_matches_frozen_scores=True, new_resampling=False,
        source_sha256={str(p): common.sha(p) for p in inputs},
        output_sha256={target.name: common.sha(target)},
        grain='One observation-location mean per protocol, model and metric; no individual-record density',
        checks=len(scores), support=local.groupby('protocol').location_id.nunique().to_dict())
    (OUT / 'verification.json').write_text(json.dumps(proof, indent=2)+'\n')
    return local, scores, [*inputs, target, OUT / 'verification.json']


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
            ax.set(xlim=(-.55, 4.55), ylim=(0, np.log1p(upper)), xticks=range(5),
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
            'All five models share 22,887 spatial sequences at 1,978 observation locations, and '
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
    path = EVIDENCE / 'observations/native_exposure_scores.csv'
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
            ('paired_contrasts', pd.read_csv(EVIDENCE/'observations/native_exposure_paired.csv'))],
            caption, [path, EVIDENCE/'observations/summary.json'], panels=2,
            uncertainty='Marginal intervals on MAE and bias; no joint confidence region')


def build_accounting(stem='figs4'):
    path = EVIDENCE / 'timing_exposure/contribution_summary.csv'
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
            'number encode the same mean absolute contribution (days); brackets give original '
            'pointwise 95% whole-weather-cell bootstrap intervals (2,000 resamples). Date and '
            'duration columns share one absolute colour scale across all three populations. '
            'Model disagreement averages all ten pairs of five models on 52,669 sequences at '
            '4,521 observation locations (4,276 weather cells); spatial and later-year columns '
            'compare each model with recorded windows on 22,887/7,593 sequences at 1,978/1,193 '
            'locations (1,955/1,181 cells). Comparisons are averaged within sequence, then sequences '
            'within observation location, then locations equally. Signed differences are split '
            'symmetrically over both orders of changing flowering date and duration under identical '
            'weather, conditional on saved fits. These populations differ; model disagreement has '
            'no observed-exposure reference. †NEM recorded-window estimates have only three spatial '
            'and two later-year locations. Separate component intervals do not test their difference. '
            'Absolute components may offset in the signed total and are not additive variance shares. '
            'Full-precision estimates, without-linear results on identical support and all thresholds '
            'are in the workbook. Zone codes are defined in Table S2; exposure is not crop injury.')
        return _finish(stem, fig, [('displayed_contributions',shown),
            ('without_linear',select_accounting(summary,'without_linear')),('all_thresholds',summary)],
            caption,[path,EVIDENCE/'timing_exposure/verification.json'],panels=1,
            interval_text='Point estimates and interval endpoints to 2 decimals; full precision in workbook')


def build_composition(stem='figs5'):
    path = EVIDENCE / 'source_balance/evaluation_scores.csv'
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
                ylabel='MLP − beta MAE (d)')
            ax.set_title(title,fontsize=12,pad=13)
            ax.tick_params(axis='x',length=0,pad=7)
            _clean(ax)
        fig.legend(handles=[Line2D([],[],marker=m,color=c,mfc=c if p=='spatial' else 'white',
            label=t) for p,t,c,m in PROTOCOLS],loc='upper center',bbox_to_anchor=(.54,.995),ncol=2,frameon=False)
        caption = ('Fig. S5. Sensitivity profiles of the MLP–beta comparison to evaluation policy. '
            '(a) Recorded-date MAE and (b) recorded-window heat-exposure MAE at daily Tmax ≥30 °C. '
            'Negative contrasts (shaded) favour MLP. Symbols and whiskers retain the original '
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
            ('same_support_reference',pd.read_csv(EVIDENCE/'concise_supplement/composition_same_support.csv')),
            ('evaluation_support',pd.read_csv(EVIDENCE/'source_balance/evaluation_support.csv'))],
            caption,[path,EVIDENCE/'source_balance/evaluation_complete.json'],panels=2)


def build_future(stem='figs6'):
    from .supplement_focus import threshold_rows
    rows=threshold_rows()
    height=15.4
    with plt.rc_context(common.STYLE):
        fig=canvas(height)
        for col,(scenario,title) in enumerate([('ssp245','SSP2-4.5'),('ssp585','SSP5-8.5')]):
            for row,(metric,bottom,ylabel) in enumerate([
                    ('phenology_share',8.9,'Phenology SS share (%)'),
                    ('ensemble_sd_d',2.0,'Ensemble SD (d)')]):
                ax=axis(fig,(2.1+col*8.6,bottom,7.35,4.3),height,'abcd'[row*2+col])
                for role,label,color,marker in [
                        ('four_on_all_five_support','Four models','#257D83','o'),
                        ('all_five_on_common_support','Five models','#B96832','D')]:
                    q=rows[rows.scenario.eq(scenario)&rows.role.eq(role)].set_index('threshold_c').loc[[25,30,35]]
                    value=q[metric].to_numpy()*(100 if row==0 else 1)
                    ax.plot([25,30,35],value,color=color,marker=marker,ms=5,lw=1.5,
                            ls='-' if marker=='o' else '--',label=label)
                if row==0:
                    ax.axhline(50,color='#8A9AA3',ls=':',lw=.9)
                    ax.set(ylim=(0,100),yticks=[0,25,50,75,100])
                    ax.set_title(title,fontsize=12,pad=13)
                else:
                    ax.set(ylim=(0,1.6),yticks=[0,.5,1.,1.5])
                ax.set(xlim=(24,36),xticks=[25,30,35],ylabel=ylabel if col==0 else '',
                    xlabel='Daily Tmax threshold (°C)' if row==1 else '')
                _clean(ax)
        fig.legend(handles=[Line2D([],[],color=c,marker=m,ls=s,label=l) for c,m,s,l in [
            ('#257D83','o','-','Four models'),('#B96832','D','--','Five models')]],
            loc='upper center',bbox_to_anchor=(.54,.995),ncol=2,frameon=False)
        caption = ('Fig. S6. Threshold sensitivity of relative attribution and absolute ensemble '
            'spread in projected heat exposure. (a, c) SSP2-4.5 and (b, d) SSP5-8.5. '
            'Upper panels show phenology-model sums of squares divided by total crossed GCM × '
            'phenology sums of squares; lower panels show total ensemble SD in days for European '
            'mean exposure changes (2041–2060 minus 1995–2014). The dotted upper-panel reference '
            'marks a 50% share. Lines link the three evaluated thresholds as visual guides; no '
            'intermediate thresholds were evaluated. Four models are beta, RF, MLP and Transformer; '
            'the five-model ensemble additionally includes linear thermal. Every point retains '
            'the identical 4,030 complete locations under every GCM, year and threshold. These '
            'are exact properties of the tested finite ensembles, so no sampling confidence '
            'bands are implied. RF and MLP share the beta backbone. GCM, phenology and interaction '
            'SS shares sum to one; all three components, their absolute SDs and regional results '
            'remain in the workbook. Relative shares alone do not measure the size of uncertainty '
            'and are not probabilities of total uncertainty. The 4,279-location four-model '
            'comparison remains a separate support sensitivity.')
        return _finish(stem,fig,[('displayed_threshold_ensembles',rows),
            ('all_regional_partitions',pd.read_csv(EVIDENCE/'heat_partition/factorial_components.csv'))],
            caption,[EVIDENCE/'heat_partition/factorial_components.csv'],panels=4,common_support=4030)


def build_all():
    return [build_windows(),build_exposure(),build_accounting(),build_composition(),build_future()]


if __name__=='__main__':
    print(json.dumps(build_all(),indent=2))
