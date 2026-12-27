"""Native publication figures from the recomputed three-model climate evidence."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from plotting import common
from . import three_model_climate as climate
from .three_model_config import FAMILIES, NAMES, PUBLICATION, ZONES
from .timing_exposure_figures import _check_labels

COLORS = {'T':'#0072B2','nonlinear_T':'#E69F00','residual_MLP':'#CC79A7'}
COMPONENT_STYLES = [('phenology','Phenology','#E69F00'),('gcm','GCM','#0072B2'),
                    ('interaction','Interaction','#7E858B')]
SHORT_NAMES = ['Linear\nthermal','Beta\nthermal','Beta +\nMLP']


def _clean(ax, grid='y'):
    ax.spines[['top','right']].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis=grid,color='#E1E7EB',lw=.6)


def _inputs(source, out):
    return [*[Path(source)/name for name in ('heat_exposure_arrays.npz','heat_site_support.csv',
        'heat_gcm_responses.csv','heat_ensemble_responses.csv')],
        *[Path(out)/(name+'.csv') for name in climate.TABLE_NAMES],
        Path(out)/'heat_exposure_arrays.npz',Path(out)/'summary.json',Path(__file__),
        Path(climate.__file__),Path(__file__).with_name('three_model_config.py'),
        Path(__file__).with_name('heat_partition.py'),Path(__file__).with_name('climate.py')]


def _export(stem, fig, tables, caption, *, source, out, publication, **extra):
    _check_labels(fig)
    publication = Path(publication)
    publication.mkdir(parents=True,exist_ok=True)
    # common._finish owns the export contract and reads this metadata constant.
    # Scope its palette to this export, restoring the shared plotting module.
    previous_colors = common.MODEL_COLORS
    common.MODEL_COLORS = COLORS
    try:
        record = common._finish(publication,stem,fig,tables,caption,inputs=_inputs(source,out),extra=dict(
            revision='author_selected_three_model_revision',
            stage_labels='Harmonized flowering-proxy to milk outputs; native source definitions remain qualified',
            families=list(FAMILIES),primary_support_sites=int(tables[-1][1].used_three_models.sum()),
            all_text_nonoverlapping=True,no_independent_model_ANOVA=True,
            no_probabilistic_total_uncertainty=True,**extra))
    finally:
        common.MODEL_COLORS = previous_colors
    proof_path = Path(out)/'verification.json'
    proof = json.loads(proof_path.read_text())
    proof['source_sha256'][str(Path(__file__).resolve())] = climate.sha(__file__)
    for path in sorted((publication/'figures').glob(stem+'*')):
        if path.is_file():
            proof['output_sha256'][str(path.resolve())] = climate.sha(path)
    proof.setdefault('figures',{})[stem] = dict(complete=True,width_cm=19.,font_pt=12,dpi=300,
        all_text_within_canvas=True,all_text_nonoverlapping=True)
    climate.write_json(proof_path,proof)
    return record


def build_main(stem='fig7', *, tables=None, source=climate.SOURCE, out=climate.OUT,
               publication=PUBLICATION):
    """Compare all three models and hold geography fixed for composition sensitivity."""
    if tables is None:
        tables = climate.prepare(source=source,out=out)
    all_ensemble, all_gcms = tables['regional_ensemble_responses'],tables['regional_gcm_responses']
    ensemble = all_ensemble[all_ensemble.role.eq('three_models')&all_ensemble.threshold_c.eq(30)].copy()
    gcms = all_gcms[all_gcms.role.eq('three_models')&all_gcms.threshold_c.eq(30)].copy()
    european = ensemble[ensemble.en_zone.eq('all')].copy()
    individual = gcms[gcms.en_zone.eq('all')].copy()
    zones = [z for z in ZONES if z in ensemble.en_zone.unique()]
    future = ensemble[ensemble.scenario.eq('ssp585')&ensemble.en_zone.isin(zones)].copy()
    matrix = future.pivot(index='family',columns='en_zone',values='future_exposure_d').loc[list(FAMILIES),zones]
    parts = tables['factorial_components']
    displayed_parts = parts[parts.scenario.eq('ssp585')&parts.threshold_c.eq(30)].copy()
    order = ['all',*zones]
    sites = int(european.sites.iloc[0])
    height = 21.2
    with plt.rc_context({**common.STYLE,'hatch.linewidth':.4}):
        fig = plt.figure(figsize=(19/2.54,height/2.54),dpi=300)
        ax = common._axis(fig,1.9,16.25,6.8,3.4,height,'a')
        for fi, family in enumerate(FAMILIES):
            for period, offset, marker in [('historical',-.22,'^'),('ssp245',0.,'o'),('ssp585',.22,'s')]:
                scenario = 'ssp245' if period=='historical' else period
                q = individual[individual.family.eq(family)&individual.scenario.eq(scenario)]
                metric = 'baseline_exposure_d' if period=='historical' else 'future_exposure_d'
                values = q.set_index('gcm').loc[list(climate.GCMS),metric].to_numpy()
                center = fi+offset
                ax.plot([center,center],[values.min(),values.max()],color=COLORS[family],lw=1)
                ax.plot(center,values.mean(),marker=marker,color=COLORS[family],
                    mfc='white' if period=='ssp585' else COLORS[family],ms=5,lw=0)
        ymax = max(5.,float(np.ceil(individual.future_exposure_d.max()/2)*2))
        ax.set(xticks=range(3),xticklabels=SHORT_NAMES,xlim=(-.5,2.5),ylim=(0,ymax),ylabel='Exposure (d)')
        ax.tick_params(axis='x',length=0)
        _clean(ax)

        ax = common._axis(fig,11.3,16.25,6.8,3.4,height,'b')
        for fi, family in enumerate(FAMILIES):
            for scenario, offset, marker in [('ssp245',-.16,'o'),('ssp585',.16,'s')]:
                q = individual[individual.family.eq(family)&individual.scenario.eq(scenario)]
                values = q.set_index('gcm').loc[list(climate.GCMS),'change_d'].to_numpy()
                center = fi+offset
                ax.plot([center,center],[values.min(),values.max()],color=COLORS[family],lw=1)
                for value, jitter in zip(values,np.linspace(-.045,.045,len(values))):
                    ax.plot(center+jitter,value,marker=marker,ms=3.7,lw=0,color=COLORS[family],
                        mfc='white' if scenario=='ssp585' else COLORS[family])
                ax.plot([center-.09,center+.09],[values.mean()]*2,color='#263D48',lw=2)
        ax.axhline(0,color='#72818A',lw=.8)
        ax.set(xticks=range(3),xticklabels=SHORT_NAMES,xlim=(-.5,2.5),ylabel='Exposure change (d)')
        ax.tick_params(axis='x',length=0)
        _clean(ax)
        fig.legend(handles=[Line2D([],[],marker=m,lw=0,color='#435762',
            mfc='white' if p=='ssp585' else '#435762',label=l) for p,m,l in
            [('historical','^','Historical'),('ssp245','o','SSP2-4.5'),('ssp585','s','SSP5-8.5')]],
            loc='center',bbox_to_anchor=(.53,20.65/height),ncol=3,frameon=False,columnspacing=1.)

        ax = common._axis(fig,3.05,10.6,13.65,3.2,height,'c')
        vmax = max(5.,float(np.ceil(matrix.to_numpy().max()/5)*5))
        image = ax.imshow(matrix.to_numpy(),aspect='auto',cmap='YlOrRd',vmin=0,vmax=vmax)
        ax.set(yticks=range(3),yticklabels=SHORT_NAMES,xticks=range(len(zones)),xticklabels=zones)
        ax.tick_params(axis='both',length=0)
        for fi,row in enumerate(matrix.to_numpy()):
            for zi,value in enumerate(row):
                ax.text(zi,fi,f'{value:.1f}',ha='center',va='center',
                    color='white' if value>vmax*.58 else '#253E4B')
        cax = fig.add_axes([16.85/19,10.6/height,.28/19,3.2/height])
        bar = fig.colorbar(image,cax=cax)
        bar.set_label('Future exposure (d)')
        bar.set_ticks(np.linspace(0,vmax,3))

        ax = common._axis(fig,2.1,1.45,11.6,6.3,height,'d')
        yy = np.arange(len(order))
        paired = {}
        for role,offset,hatch in [('three_models',-.17,None),('beta_pair',.17,'//')]:
            q = displayed_parts[displayed_parts.role.eq(role)].set_index('en_zone').loc[order]
            paired[role] = q
            left = np.zeros(len(order))
            for component,_,color in COMPONENT_STYLES:
                values = 100*q[component+'_share'].to_numpy()
                ax.barh(yy+offset,values,left=left,height=.29,color=color,hatch=hatch,
                    edgecolor='#536572' if hatch else color,linewidth=.2 if hatch else 0.)
                left += values
        for y,three_sd,pair_sd in zip(yy,paired['three_models'].ensemble_sd_d,paired['beta_pair'].ensemble_sd_d):
            ax.text(119,y,f'{three_sd:.2f} / {pair_sd:.2f}',ha='center',va='center',clip_on=False)
        ax.text(1.19,1.045,'SD: 3 / 2 (d)',transform=ax.transAxes,ha='center',va='bottom')
        for y in yy[:-1]+.5:
            ax.axhline(y,color='#D7E0E5',lw=.5,zorder=0)
        ax.set(yticks=yy,yticklabels=['Europe',*zones],xlim=(0,100),xticks=[0,25,50,75,100],
            ylim=(len(order)-.5,-.5),xlabel='Finite-ensemble sum of squares (%)')
        ax.tick_params(axis='y',length=0)
        _clean(ax,'x')
        fig.legend(handles=[Patch(facecolor='white',edgecolor='#536572',label='Three models'),
            Patch(facecolor='white',edgecolor='#536572',hatch='//',label='Beta pair')],
            loc='center',bbox_to_anchor=(.5,9.65/height),ncol=2,frameon=False,columnspacing=1.)
        fig.legend(handles=[Patch(facecolor=c,label=l) for _,l,c in COMPONENT_STYLES],
            loc='center',bbox_to_anchor=(.5,8.9/height),ncol=3,frameon=False,columnspacing=1.)
        caption = ('Fig. 7. Projected heat exposure and sensitivity to phenology ensemble membership. '
            f'All panels use the same {sites:,} complete locations (Section 2.9). '
            '(a) European daily Tmax ≥30 °C exposure: symbols show five-GCM means; lines show full ranges. '
            '(b) Changes from 1995–2014 to 2041–2060: small symbols denote individual GCMs, dark marks means and '
            'lines ranges. Ranges are not confidence intervals. (c) Regional absolute exposure under SSP5-8.5. '
            '(d) Exact crossed sums-of-squares shares of SSP5-8.5 exposure changes for three models (upper) and '
            'the beta pair (hatched below), retaining identical locations. Right: SD for three/two models, '
            'sqrt(total SS/15) and sqrt(total SS/10), respectively. Shared beta components limit independence; '
            'shares describe the tested finite ensembles. Exposure uses fractional flowering-proxy-to-milk '
            'overlap and does not establish female-silking exposure, injury or yield loss.')
        workbook = [('plotted_europe_exposure',european),('individual_GCMs',individual),
            ('plotted_future_exposure',future),('plotted_regional_partition',displayed_parts),
            ('all_regional_GCMs',all_gcms),('all_regional_ensemble',all_ensemble),
            ('all_factorial_components',parts),('composition_sensitivity',tables['composition_sensitivity']),
            ('hotspot_leaders',tables['hotspot_leaders']),('hotspot_counts',tables['hotspot_counts']),
            ('regional_support',tables['regional_support']),('site_support',tables['site_support'])]
        return _export(stem,fig,workbook,caption,source=source,out=out,publication=publication,
            panels=4,primary_threshold_c=30.,factorial_roles=['three_models','beta_pair'],
            spread_definition='sqrt(total_SS/(G*M)); finite-ensemble population SD')


def build_supplement(stem='figs6', *, tables=None, source=climate.SOURCE,out=climate.OUT,
                     publication=PUBLICATION):
    """Show how threshold and tested ensemble change relative and absolute spread."""
    if tables is None:
        tables = climate.prepare(source=source,out=out)
    parts = tables['factorial_components']
    european = parts[parts.en_zone.eq('all')].copy()
    height = 15.4
    sd_max = max(1.5,float(np.ceil(european.ensemble_sd_d.max()*2)/2))
    with plt.rc_context(common.STYLE):
        fig = plt.figure(figsize=(19/2.54,height/2.54),dpi=300)
        for col,(scenario,title) in enumerate([('ssp245','SSP2-4.5'),('ssp585','SSP5-8.5')]):
            for row,(metric,bottom,ylabel) in enumerate([
                    ('phenology_share',8.9,'Phenology SS share (%)'),
                    ('ensemble_sd_d',2.,'Ensemble SD (d)')]):
                ax = common._axis(fig,2.1+col*8.6,bottom,7.25,4.3,height,'abcd'[row*2+col])
                for role,label,color,marker,line in [
                        ('three_models','Three models','#257D83','o','-'),
                        ('beta_pair','Beta pair','#B96832','D','--')]:
                    q = european[european.scenario.eq(scenario)&european.role.eq(role)]
                    q = q.set_index('threshold_c').loc[list(climate.THRESHOLDS)]
                    values = q[metric].to_numpy()*(100 if row==0 else 1)
                    ax.plot(climate.THRESHOLDS,values,color=color,marker=marker,ms=5,lw=1.5,ls=line,label=label)
                if row==0:
                    ax.axhline(50,color='#8A9AA3',ls=':',lw=.9)
                    ax.set(ylim=(0,100),yticks=[0,25,50,75,100])
                    ax.set_title(title,fontsize=12,pad=13)
                else:
                    ax.set(ylim=(0,sd_max),yticks=np.linspace(0,sd_max,4))
                ax.set(xlim=(24,36),xticks=[25,30,35],ylabel=ylabel if col==0 else '',
                    xlabel='Daily Tmax threshold (°C)' if row==1 else '')
                _clean(ax)
        fig.legend(handles=[Line2D([],[],color=c,marker=m,ls=s,label=l) for c,m,s,l in
            [('#257D83','o','-','Three models'),('#B96832','D','--','Beta pair')]],
            loc='upper center',bbox_to_anchor=(.54,.995),ncol=2,frameon=False)
        sites = int(european.sites.iloc[0])
        caption = ('Fig. S6. Threshold and ensemble-composition sensitivity of relative attribution and '
            'absolute spread in European mean projected heat-exposure changes. (a, c) SSP2-4.5 and (b, d) '
            'SSP5-8.5. Upper panels show phenology-model SS divided by total crossed GCM × phenology-model '
            'SS; lower panels show ensemble SD in days for 2041–2060 minus 1995–2014. The dotted reference '
            'marks a 50% share. Lines connect the three evaluated daily Tmax thresholds as visual guides; '
            'intermediate thresholds were not evaluated. The three-model ensemble includes linear thermal, '
            'beta thermal and beta + MLP; the beta pair retains beta thermal and beta + MLP. Every point '
            f'uses the identical {sites:,} complete locations, so the comparison changes model composition '
            'without changing geography. These exact finite-ensemble properties carry no sampling confidence '
            'bands. Beta + MLP shares the fitted beta backbone. The workbook includes all GCM, phenology and '
            'interaction SS shares and absolute component SDs; component SD squares sum to ensemble variance. '
            'Relative shares alone do not measure the magnitude of spread and are not probabilities of '
            'total uncertainty. Conditional flowering-proxy-to-milk exposure does not establish female '
            'silking, injury or yield loss.')
        workbook = [('displayed_threshold_ensembles',european),('all_regional_partitions',parts),
            ('composition_sensitivity',tables['composition_sensitivity']),
            ('regional_support',tables['regional_support']),('site_support',tables['site_support'])]
        return _export(stem,fig,workbook,caption,source=source,out=out,publication=publication,
            panels=4,thresholds_c=list(climate.THRESHOLDS),factorial_roles=['three_models','beta_pair'])


def build_all(*, tables=None, source=climate.SOURCE,out=climate.OUT,publication=PUBLICATION):
    if tables is None:
        tables = climate.prepare(source=source,out=out)
    kwargs = dict(tables=tables,source=source,out=out,publication=publication)
    return [build_main(**kwargs),build_supplement(**kwargs)]


if __name__ == '__main__':
    print(json.dumps(build_all(),indent=2))
