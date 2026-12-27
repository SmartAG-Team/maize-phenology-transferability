"""Presentation-only redesign of main accuracy and regional model-choice results.

Select frozen estimates and confidence bands. No fitting, resampling, weighting
or recomputation of scientific estimates is performed here.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

from data_paths import release_directory
from plotting import common
from research.iowa_beta_qc.data import BASE
from .figures import EVIDENCE, PUBLICATION, FAMILIES, NAMES, canvas, axis
from .model_choice import ZONES
from .timing_exposure_figures import _check_labels

OUT = EVIDENCE / 'main_result_visuals'
INK = '#263F4C'
PROTOCOLS = [('random','Grouped random'), ('spatial','Spatial'),
             ('temporal_2011','Later years')]
COMPARATORS = [f for f in FAMILIES if f != 'nonlinear_T']
EFFECT_MAP = LinearSegmentedColormap.from_list('earlier_later',
    ['#365F80','#769EB8','#D1E0E8','#F7F7F3','#E8D7C9','#CB946F','#96512E'])


def _signed(value, decimals=2):
    # Avoid a visually misleading signed zero after display rounding.
    return ('0.'+'0'*decimals if abs(value) < .5*10**(-decimals)
            else f'{value:+.{decimals}f}'.replace('-','−'))


def prepare():
    """Write selections retaining the exact values and original band families."""
    OUT.mkdir(exist_ok=True)
    paths = [release_directory(BASE)/'analysis/day_overall.csv',
        EVIDENCE/'regional_statistics/regional_effects.csv',
        EVIDENCE/'regional_statistics/regional_interactions.csv']
    scores, effects, interactions = [pd.read_csv(p) for p in paths]
    displayed_scores = scores[scores.protocol.isin([p for p,_ in PROTOCOLS]) &
        scores.family.isin(FAMILIES) & scores.metric.isin(['mae_days','bias_days'])].copy()
    regional = effects[effects.method.eq('weather_cell') & effects.en_zone.isin(ZONES) &
        effects.family.isin(COMPARATORS) & effects.metric.isin(['start_d','duration_d'])].copy()
    regional['band_excludes_zero'] = regional.low.gt(0) | regional.high.lt(0)
    direct = interactions[interactions.method.eq('weather_cell') & interactions.en_zone.eq('MDS') &
        interactions.family.isin(COMPARATORS) & interactions.metric.isin(['start_d','duration_d'])].copy()
    for table, keys, count in [(displayed_scores,['protocol','family','metric'],30),
            (regional,['en_zone','family','metric'],80), (direct,['family','metric'],8)]:
        assert len(table)==count and not table.duplicated(keys).any()
        assert np.isfinite(table[['value','low','high']]).all().all()
        assert table.low.le(table.value).all() and table.high.ge(table.value).all()
    assert regional.family_size.eq(120).all()
    assert direct.family_size.eq(108).all() and direct.reference_region.eq('ATC').all()
    tables = dict(displayed_scores=displayed_scores,displayed_regional_effects=regional,
                  displayed_interactions=direct)
    for name, table in tables.items():table.to_csv(OUT/(name+'.csv'),index=False)
    proof = dict(complete=True,new_fitting=False,new_resampling=False,new_statistical_estimates=False,
        source_sha256={str(p):common.sha(p) for p in [*paths,
            EVIDENCE/'regional_statistics/verification.json',Path(__file__)]},
        output_sha256={name+'.csv':common.sha(OUT/(name+'.csv')) for name in tables},
        selected_rows={name:len(q) for name,q in tables.items()},
        regional_band_family=120,interaction_band_family=108,
        matrix_outline='Original simultaneous lower bound >0 or upper bound <0, before rounding',
        interpretation='Frozen post-fit scores and paired regional contrasts; no new inferential analysis')
    (OUT/'verification.json').write_text(json.dumps(proof,indent=2)+'\n')
    return tables, scores, effects, interactions


def _finish(stem, fig, tables, caption, **extra):
    _check_labels(fig)
    return common._finish(PUBLICATION,stem,fig,tables,caption,
        inputs=[Path(__file__),OUT/'verification.json',
            release_directory(BASE)/'analysis/day_overall.csv',
            EVIDENCE/'regional_statistics/regional_effects.csv',
            EVIDENCE/'regional_statistics/regional_interactions.csv'],
        extra=dict(all_text_collision_checked=True,new_fits=False,new_resampling=False,
            visual_revision='Main result figures, 2026-11-12',**extra))


def build_accuracy(tables, source_scores, stem='fig3'):
    scores = tables['displayed_scores']
    height = 18.4
    with plt.rc_context(common.STYLE):
        fig = canvas(height)
        fig.text(3.45/19,17.35/height,'Mean absolute error',fontweight='bold',color=INK)
        fig.text(18.45/19,17.35/height,'Lower is better',ha='right',color=INK)
        for j,(protocol,title) in enumerate(PROTOCOLS):
            ax = axis(fig,(3.45+5*j,11.0,3.50,4.6),height,'abc'[j])
            q = scores[scores.protocol.eq(protocol) & scores.metric.eq('mae_days')].set_index('family').loc[FAMILIES]
            for i,family in enumerate(FAMILIES):
                r = q.loc[family];color=common.MODEL_COLORS[family]
                if i%2==0:ax.axhspan(i-.46,i+.46,color='#F3F6F7',lw=0,zorder=0)
                ax.hlines(i,0,r.value,color=color,lw=4.0,alpha=.34,zorder=2)
                ax.errorbar(r.value,i,xerr=[[r.value-r.low],[r.high-r.value]],
                    fmt='o',color=color,ms=5.5,capsize=3,lw=1.3,zorder=3)
                ax.text(1.065,i,f'{r.value:.2f}',transform=ax.get_yaxis_transform(),
                    ha='left',va='center',color=INK,fontweight='bold')
            ax.set(xlim=(0,10.3),xticks=[0,5,10],ylim=(4.6,-.6),
                yticks=range(5),yticklabels=[NAMES[f] for f in FAMILIES] if j==0 else [],xlabel='MAE (d)')
            ax.spines[['top','right','left']].set_visible(False)
            ax.tick_params(axis='y',length=0,pad=7)
            ax.grid(axis='x',color='#DDE5E9',lw=.6)
            ax.set_axisbelow(True)
            fig.text((5.95+5*j)/19,16.3/height,title,ha='center',color=INK)

        fig.text(3.45/19,9.4/height,'Signed bias',fontweight='bold',color=INK)
        ax = axis(fig,(3.45,3.1,15.,6.0),height,'d')
        ax.texts[0].set_position((-.055,1.035))
        indexed = scores[scores.metric.eq('bias_days')].set_index(['family','protocol'])
        values = np.array([[indexed.loc[(f,p),'value'] for p,_ in PROTOCOLS] for f in FAMILIES])
        ax.imshow(values,cmap=EFFECT_MAP,vmin=-8,vmax=8,aspect='auto',interpolation='nearest')
        for i,family in enumerate(FAMILIES):
            for j,(protocol,_) in enumerate(PROTOCOLS):
                r=indexed.loc[(family,protocol)]
                text=f'{_signed(r.value)}\n[{_signed(r.low)}, {_signed(r.high)}]'
                ax.text(j,i,text,ha='center',va='center',linespacing=1.15,
                    color='white' if abs(r.value)>5.3 else INK)
        ax.set(xticks=range(3),xticklabels=[t for _,t in PROTOCOLS],yticks=range(5),
            yticklabels=[NAMES[f] for f in FAMILIES])
        ax.set_xticks(np.arange(-.5,3,1),minor=True)
        ax.set_yticks(np.arange(-.5,5,1),minor=True)
        ax.grid(which='minor',color='white',lw=2)
        ax.tick_params(which='both',length=0,pad=7)
        for spine in ax.spines.values():spine.set_visible(False)
        cbax=fig.add_axes([6/19,1.35/height,9/19,.28/height])
        cb=fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(-8,8),cmap=EFFECT_MAP),
                       cax=cbax,orientation='horizontal')
        cb.set_ticks([-8,-4,0,4,8]);cb.set_ticklabels(['−8','−4','0','+4','+8'])
        cb.set_label('Bias (d; simulated − observed)',fontsize=12)
        caption = ('Fig. 3. Accuracy and directional bias across validation settings. '
            '(a–c) Pooled MAE under grouped random, buffered spatial and later-year validation; '
            'the later-year test calibrates before 2011 and tests from 2011. Stems begin at zero, '
            'dots show MAE, whiskers show the original pointwise 95% whole-weather-cell bootstrap '
            'intervals, and the right-hand values retain two decimals. Identical horizontal '
            'scales and model order are used across the three panels. (d) Signed bias under '
            'the same validation designs. Colour encodes bias; each cell gives the estimate '
            'and original 95% interval in brackets, in days. Negative bias means earlier '
            'predictions. DWD and C2D2 are pooled with equal record weights on identical '
            'finite-prediction records across all five models within each validation design. '
            'Scores combine dated-event arrival errors and assessment interval-compatibility '
            'errors; compatible stage assessments score zero. Native biological criteria remain '
            'distinct. Validation populations differ, so columns do not isolate a temporal or '
            'warming effect. Intervals condition on saved fitted models; no resampling is '
            'performed for this display.')
        return _finish(stem,fig,[('plotted_score_intervals',scores),('source_scores',source_scores)],
            caption,panels=4,zero_origin_MAE=True,intervals='Original pointwise whole-weather-cell bootstrap')


def build_regional(tables, all_effects, all_interactions, stem='fig4'):
    regional=tables['displayed_regional_effects'];direct=tables['displayed_interactions']
    height=19.5
    with plt.rc_context(common.STYLE):
        fig=canvas(height)
        for col,(metric,title) in enumerate([('start_d','Flowering date'),
                                           ('duration_d','Flowering-to-milk duration')]):
            ax=axis(fig,(2.0+8.5*col,9.3,8.05,7.0),height,'ab'[col])
            ax.texts[0].set_position((-.05,1.035))
            q=regional[regional.metric.eq(metric)].set_index(['en_zone','family'])
            values=np.array([[q.loc[(z,f),'value'] for f in COMPARATORS] for z in ZONES])
            ax.imshow(values,cmap=EFFECT_MAP,vmin=-20,vmax=20,aspect='auto',interpolation='nearest')
            for i,zone in enumerate(ZONES):
                for j,family in enumerate(COMPARATORS):
                    r=q.loc[(zone,family)]
                    if r.band_excludes_zero:
                        ax.add_patch(Rectangle((j-.48,i-.43),.96,.86,fill=False,
                            edgecolor='#334B58',linewidth=.85))
                    ax.text(j,i,_signed(r.value),ha='center',va='center',
                        color='white' if abs(r.value)>13 else INK,
                        fontweight='bold' if r.band_excludes_zero else 'normal')
            ax.set(xticks=range(4),xticklabels=[NAMES[f].replace(' thermal','\nthermal') for f in COMPARATORS],
                yticks=range(len(ZONES)),yticklabels=ZONES if col==0 else [])
            for tick in ax.get_yticklabels():
                if tick.get_text() in ['ATC','MDS']:tick.set_fontweight('bold')
            ax.set_xticks(np.arange(-.5,4,1),minor=True)
            ax.set_yticks(np.arange(-.5,10,1),minor=True)
            ax.grid(which='minor',color='white',lw=1.3)
            ax.tick_params(which='both',length=0,pad=7)
            for spine in ax.spines.values():spine.set_visible(False)
            ax.set_title(title,fontsize=12,pad=15,color=INK)

        cbax=fig.add_axes([5.775/19,18.35/height,9/19,.28/height])
        cb=fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(-20,20),cmap=EFFECT_MAP),
                       cax=cbax,orientation='horizontal')
        cb.set_ticks([-20,-10,0,10,20]);cb.set_ticklabels(['−20','−10','0','+10','+20'])
        cb.set_label('Model − beta (d)',fontsize=12,labelpad=7)
        cb.ax.xaxis.set_label_position('top')
        fig.text(10.275/19,7.6/height,'Outlined cells: simultaneous 95% band excludes zero',
                 ha='center',color=INK)
        fig.text(10.275/19,6.65/height,'Mediterranean South − Atlantic Central',
                 ha='center',fontweight='bold',color=INK)

        for col,(metric,limits,ticks) in enumerate([
                ('start_d',(-21,8),[-20,-10,0,5]),
                ('duration_d',(-11,4.5),[-10,-5,0,4])]):
            ax=axis(fig,(3.0+8.5*col,1.6,6.05,4.1),height,'cd'[col])
            q=direct[direct.metric.eq(metric)].set_index('family').loc[COMPARATORS]
            ax.axvline(0,color='#82959F',ls='--',lw=.9)
            for i,family in enumerate(COMPARATORS):
                r=q.loc[family];color=common.MODEL_COLORS[family]
                assert limits[0] <= r.low <= r.value <= r.high <= limits[1]
                ax.errorbar(r.value,i,xerr=[[r.value-r.low],[r.high-r.value]],
                    fmt=['o','s','D','^'][i],color=color,ms=5,capsize=3,lw=1.25)
                ax.annotate(_signed(r.value),(r.value,i),xytext=(0,7),
                    textcoords='offset points',ha='center',va='bottom',color=INK)
            ax.set(xlim=limits,xticks=ticks,ylim=(3.65,-.95),yticks=range(4),
                yticklabels=[NAMES[f].replace(' thermal','\nthermal') for f in COMPARATORS] if col==0 else [],
                xlabel='Regional interaction (d)')
            ax.spines[['top','right','left']].set_visible(False)
            ax.tick_params(axis='y',length=0,pad=7)
            ax.grid(axis='x',color='#E1E7EB',lw=.6)
            ax.set_axisbelow(True)
        caption = ('Fig. 4. Regional fingerprints and direct contrasts of model-choice effects. '
            '(a, b) Flowering-proxy date and flowering-to-milk duration, each minus beta thermal '
            'on identical historical sequences. Cell colour and numbers show equal-location '
            'regional means to two decimals; the panels share a symmetric −20 to +20 d scale. Outlined, bold '
            'cells have original simultaneous 95% bands excluding zero across the declared '
            '120-contrast family (four models × ten regions × three outcomes, including '
            'exposure retained in the workbook). All 80 date/duration contrasts are shown, '
            'including those whose bands include zero; full-precision estimates and band '
            'endpoints accompany the workbook. Positive values mean later flowering or longer '
            'duration. (c, d) Direct Mediterranean South minus Atlantic Central interactions '
            'for the corresponding outcomes, using a separate simultaneous 95% family of '
            '108 regional interactions. Points and whiskers retain the original shared '
            'weather-cell multiplier estimates/bands; labels give two decimals. Lower-panel '
            'horizontal ranges differ. All models share 52,669 sequences at 4,521 observation '
            'locations. Sequence means are formed within location before equal-location '
            'regional aggregation. Inference conditions on saved fits and regional observation '
            'mixtures; native flowering criteria remain source specific. The complete regional '
            'effects, interactions and 50/100 km block sensitivities remain in the workbook '
            'and Fig. S1. Zone codes are defined in Table S2.')
        return _finish(stem,fig,[('displayed_regional_effects',regional),('displayed_interactions',direct),
            ('regional_effects',all_effects),('regional_interactions',all_interactions)],caption,
            panels=4,regional_simultaneous_family=120,interaction_simultaneous_family=108,
            matrix_outline='Band exclusion of zero, classified before display rounding',common_support_sequences=52669)


def integrate(article, supplement):
    for _, paragraphs in article['sections']:
        paragraphs[:]=[p.replace('Direct interactions confirmed regional variation in model effects.',
            'Direct interactions confirmed regional variation in model effects (Fig. 4c–d).') for p in paragraphs]
    from .story_figures import integrate as story_integrate
    return story_integrate(article,supplement)


def build_all():
    tables,scores,effects,interactions=prepare()
    from .story_figures import build_all as story_figures
    return story_figures(scores,effects,interactions)


if __name__=='__main__':
    print(json.dumps(build_all(),indent=2))
