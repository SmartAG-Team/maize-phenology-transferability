"""Paired model effects, regional interactions and spatial resampling sensitivity."""
from pathlib import Path
import json

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from pyproj import Transformer

from plotting import common
from research.iowa_beta_qc.data import ROOT,sha
from .model_choice import SOURCE,FAMILIES,METRICS,ZONES,summarize

OUT=ROOT/'data/simulation_results/earths_future_revision_20261101/regional_statistics'
METHODS=[('weather_cell',0.,0.),('block50_origin0',50.,0.),('block50_origin25',50.,.5),
    ('block100_origin0',100.,0.),('block100_origin50',100.,.5)]


def simultaneous_bands(point,draws,alpha=.05):
    point,draws=np.asarray(point,float),np.asarray(draws,float)
    if (point.ndim!=1 or draws.ndim!=2 or draws.shape[1]!=len(point) or len(draws)<2 or
            not np.isfinite(point).all() or not np.isfinite(draws).all()):
        raise ValueError('Aligned finite point estimates and at least two bootstrap draws required')
    se=draws.std(axis=0,ddof=1)
    active=se>1e-12*np.maximum(1.,abs(point))
    standardized=np.zeros_like(draws)
    standardized[:,active]=(draws[:,active]-point[active])/se[active]
    critical=float(np.quantile(abs(standardized).max(axis=1),1-alpha))
    width=critical*se;width[~active]=0.
    return dict(value=point,low=point-width,high=point+width,se=se,
        critical=critical,family_size=len(point),degenerate=~active)


def regional_draws(frame,values,*,groups=None,replicates=4000,seed=20261110):
    """Shared positive cell multipliers keep every region and paired outcome aligned."""
    values=np.asarray(values,float)
    if (values.ndim!=2 or len(values)!=len(frame) or len(frame)==0 or
            not np.isfinite(values).all() or replicates<2):
        raise ValueError('Aligned finite location values and bootstrap replicates required')
    labels=frame.weather_cell.to_numpy() if groups is None else np.asarray(groups)
    if labels.shape!=(len(frame),) or pd.isna(labels).any():
        raise ValueError('Aligned finite cluster labels required')
    codes,clusters=pd.factorize(labels,sort=True)
    regions=sorted(frame.en_zone.unique());m=values.shape[1]
    sums=np.zeros((len(clusters),len(regions)*m));counts=np.zeros((len(clusters),len(regions)))
    constants={}
    for r,zone in enumerate(regions):
        mask=frame.en_zone.eq(zone).to_numpy();sl=slice(r*m,(r+1)*m)
        np.add.at(sums[:,sl],codes[mask],values[mask])
        np.add.at(counts[:,r],codes[mask],1.)
        for j in np.flatnonzero(np.ptp(values[mask],axis=0)<1e-13):
            constants[r*m+j]=values[mask,j][0]
    point=sums.sum(axis=0)/np.repeat(counts.sum(axis=0),m)
    draws=np.empty((replicates,len(point)));rng=np.random.default_rng(seed)
    for begin in range(0,replicates,128):
        end=min(begin+128,replicates)
        weights=rng.exponential(size=(end-begin,len(clusters)))
        draws[begin:end]=(weights@sums)/np.repeat(weights@counts,m,axis=1)
    for j,value in constants.items():point[j]=value;draws[:,j]=value
    return point,draws,[(zone,j) for zone in regions for j in range(m)]


def interaction_draws(point,draws,keys,reference='ATC'):
    at={key:i for i,key in enumerate(keys)}
    selected=[key for key in keys if key[0]!=reference]
    if any((reference,j) not in at for _,j in selected):
        raise ValueError('Reference region must contain every paired contrast')
    source=np.array([at[key] for key in selected]);baseline=np.array([at[(reference,j)] for _,j in selected])
    return point[source]-point[baseline],draws[:,source]-draws[:,baseline],selected


def spatial_blocks(frame,width_km,offset_fraction=0.):
    if width_km<=0 or not 0<=offset_fraction<1:
        raise ValueError('Positive block width and an origin fraction in [0,1) required')
    cells=frame.groupby('weather_cell')[['latitude','longitude']].mean()
    projection=Transformer.from_crs('EPSG:4326','EPSG:3035',always_xy=True)
    x,y=projection.transform(cells.longitude.to_numpy(),cells.latitude.to_numpy())
    side=width_km*1000
    bx=np.floor(np.asarray(x)/side-offset_fraction).astype(int)
    by=np.floor(np.asarray(y)/side-offset_fraction).astype(int)
    mapping=dict(zip(cells.index,[f'{a}:{b}' for a,b in zip(bx,by)]))
    return frame.weather_cell.map(mapping).to_numpy()


def paired_locations(records):
    tables=summarize(records)
    metadata=records.groupby('location_id')[['weather_cell','source','latitude','longitude','en_zone']].first()
    if not records.groupby('location_id')[['weather_cell','source','latitude','longitude','en_zone']].nunique().eq(1).all().all():
        raise ValueError('An observation location must retain its metadata')
    local=tables['location_means'].set_index(['location_id','family'])
    index=metadata.index
    beta=local.xs('nonlinear_T',level='family').loc[index]
    columns=[];values=[]
    for metric in METRICS:
        for family in FAMILIES:
            if family=='nonlinear_T':continue
            columns.append((metric,family))
            values.append((local.xs(family,level='family').loc[index,metric]-beta[metric]).to_numpy())
    return metadata.reset_index(),np.stack(values,axis=1),columns


def _table(point,draws,keys,columns,frame,groups,method,interaction=False):
    band=simultaneous_bands(point,draws)
    pointwise=np.quantile(draws,[.025,.975],axis=0);rows=[]
    for i,(zone,j) in enumerate(keys):
        metric,family=columns[j];mask=frame.en_zone.eq(zone).to_numpy()
        rows.append(dict(method=method,en_zone=zone,metric=metric,family=family,
            value=float(point[i]),low=float(band['low'][i]),high=float(band['high'][i]),
            pointwise_low=float(pointwise[0,i]),pointwise_high=float(pointwise[1,i]),
            bootstrap_se=float(band['se'][i]),critical=band['critical'],family_size=band['family_size'],
            degenerate=bool(band['degenerate'][i]),observation_locations=int(mask.sum()),
            clusters=int(pd.Series(np.asarray(groups)[mask]).nunique()),
            reference_region='ATC' if interaction else '',reference_model='nonlinear_T'))
    return pd.DataFrame(rows)


def prepare(replicates=4000,seed=20261110):
    OUT.mkdir(parents=True,exist_ok=True)
    source_paths=[SOURCE/'unit_exposures.csv.gz',ROOT/'code/research/earths_future_revision/model_choice.py',Path(__file__)]
    hashes={str(p):sha(p) for p in source_paths};config=dict(replicates=replicates,seed=seed,methods=METHODS)
    proof_path=OUT/'verification.json'
    if proof_path.exists():
        proof=json.loads(proof_path.read_text())
        if (proof.get('source_sha256')==hashes and proof.get('config')==json.loads(json.dumps(config)) and
                all((OUT/p).is_file() and sha(OUT/p)==h for p,h in proof['output_sha256'].items())):
            return {name:pd.read_csv(OUT/(name+'.csv')) for name in ['regional_effects','regional_interactions','location_contrasts']}
    records=pd.read_csv(source_paths[0]);frame,values,columns=paired_locations(records)
    effects=[];interactions=[]
    location=frame.copy()
    for j,(metric,family) in enumerate(columns):location[f'{family}__{metric}']=values[:,j]
    for method,width,offset in METHODS:
        groups=frame.weather_cell.to_numpy() if not width else spatial_blocks(frame,width,offset)
        point,draws,keys=regional_draws(frame,values,groups=groups,replicates=replicates,seed=seed)
        effects.append(_table(point,draws,keys,columns,frame,groups,method))
        ip,idraws,ikeys=interaction_draws(point,draws,keys)
        interactions.append(_table(ip,idraws,ikeys,columns,frame,groups,method,True))
        if method=='weather_cell':
            np.savez_compressed(OUT/'primary_draws.npz',point=point,draws=draws,
                zone=np.array([z for z,j in keys]),metric=np.array([columns[j][0] for z,j in keys]),
                family=np.array([columns[j][1] for z,j in keys]))
        print('Regional inference '+method,flush=True)
    effects=pd.concat(effects,ignore_index=True);interactions=pd.concat(interactions,ignore_index=True)
    primary=effects[effects.method.eq('weather_cell')]
    # Reproduce regional mean differences independently from the existing release.
    published=pd.read_csv(OUT.parent/'model_choice/regional_contrasts.csv')
    merged=primary.merge(published,on=['en_zone','family'],validate='many_to_one')
    for metric in METRICS:
        q=merged[merged.metric.eq(metric)]
        np.testing.assert_allclose(q.value,q[metric],atol=1e-11,rtol=0)
    tables=dict(regional_effects=effects,regional_interactions=interactions,location_contrasts=location)
    for name,table in tables.items():table.to_csv(OUT/(name+'.csv'),index=False)
    summary=dict(complete=True,sequences=int(records.u.nunique()),observation_locations=len(frame),
        regional_family_size=int(primary.family_size.iloc[0]),interaction_family_size=int(interactions.family_size.iloc[0]),
        bootstrap='Shared whole-weather-cell Exp(1) multipliers; fixed-SE max-standardized-deviation simultaneous 95% bands',
        aggregation='Sequence means within source-specific observation location, then equal-location regional means',
        interaction='Each model-minus-beta regional effect minus its corresponding Atlantic Central effect',
        spatial_sensitivity='50/100 km EPSG:3035 blocks at two diagonal grid origins; whole weather cells stay together',
        scope='Conditional on frozen fitted models and observed regional compositions; blocks are sensitivity choices, not estimated independence ranges',
        independently_replayed_regional_means=True,
        minimum_primary_regional_cells=int(primary.clusters.min()))
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    outputs=[*OUT.glob('*.csv'),OUT/'primary_draws.npz',OUT/'summary.json']
    proof=dict(complete=True,source_sha256=hashes,config=config,
        output_sha256={p.name:sha(p) for p in outputs})
    proof_path.write_text(json.dumps(proof,indent=2)+'\n')
    return tables


def build_figure(stem='stat_regional_effects'):
    from .figures import PUBLICATION,canvas,axis,clean
    from .timing_exposure_figures import _check_labels
    tables=prepare();data=tables['regional_effects'];selected=data[data.method.eq('weather_cell')]
    height=16.4;families=[f for f in FAMILIES if f!='nonlinear_T']
    names=dict(T='Linear thermal',residual_RF='RF',residual_MLP='MLP',thermal_transformer='Transformer')
    with plt.rc_context(common.STYLE):
        fig=canvas(height)
        for c,(metric,title) in enumerate([('start_d','Flowering date'),('duration_d','Flowering-to-milk duration')]):
            ax=axis(fig,(1.8+c*8.7,2.1,7.25,12.0),height,'ab'[c])
            ax.axvline(0,color='#84949D',lw=.9,ls='--')
            for j,family in enumerate(families):
                q=selected[selected.metric.eq(metric)&selected.family.eq(family)].set_index('en_zone').loc[ZONES]
                y=np.arange(len(ZONES))+(j-1.5)*.14
                ax.errorbar(q.value,y,xerr=np.vstack([q.value-q.low,q.high-q.value]),
                    fmt='o',ms=4.2,color=common.MODEL_COLORS[family],capsize=2,lw=1.)
            shown=selected[selected.metric.eq(metric)]
            lo=np.floor(shown.low.min()/5)*5;hi=np.ceil(shown.high.max()/5)*5
            ticks=MaxNLocator(nbins=4,integer=True).tick_values(lo,hi)
            ax.set_xlim(lo,hi);ax.set_xticks(ticks[(ticks>=lo)&(ticks<=hi)])
            ax.set(yticks=range(len(ZONES)),yticklabels=ZONES if c==0 else [],ylim=(9.6,-.6),
                xlabel='Difference from beta (d)')
            ax.set_title(title,fontsize=12,pad=13);ax.tick_params(axis='y',length=0)
            clean(ax,grid='x')
        fig.legend(handles=[Line2D([],[],marker='o',ls='',color=common.MODEL_COLORS[f],label=names[f]) for f in families],
            loc='upper center',bbox_to_anchor=(.53,.995),ncol=4,frameon=False,columnspacing=1.2,handletextpad=.3)
        _check_labels(fig)
        caption=('Fig. 4. Paired regional effects of phenology-model choice. (a) Flowering-proxy date and '
            '(b) flowering-to-milk duration, each minus beta thermal on identical historical sequences. '
            'Points are equal-location means; bars are simultaneous 95% shared weather-cell multiplier '
            'bootstrap bands for the declared family of 120 contrasts (four models × ten regions × '
            'three outcomes, including exposure retained in the workbook). All models share 52,669 '
            'sequences at 4,521 observation locations. Positive values indicate later flowering or '
            'longer duration. The bands condition on saved fits and regional observation mixtures. '
            'Direct region-by-model contrasts against Atlantic Central and 50/100 km block sensitivities '
            'are retained in the numerical evidence. Native flowering definitions remain source specific. '
            'Zone codes are defined in Table S4.')
        return common._finish(PUBLICATION,stem,fig,[(k,v) for k,v in tables.items() if k!='location_contrasts'],caption,
            inputs=[OUT/'verification.json',OUT/'regional_effects.csv',OUT/'regional_interactions.csv'],
            extra=dict(complete=True,paired=True,simultaneous_family=120,all_text_collision_checked=True))


def build_sensitivity_figure(stem='stat_spatial_robustness'):
    from .figures import PUBLICATION,canvas,axis,clean
    from .timing_exposure_figures import _check_labels
    tables=prepare();data=tables['regional_interactions'];families=[f for f in FAMILIES if f!='nonlinear_T']
    method_names=['Weather cells','50 km · origin 0','50 km · origin 25','100 km · origin 0','100 km · origin 50']
    colors=['#263C46','#0072B2','#56B4E9','#D55E00','#E69F00'];height=13.4;plotted=[]
    with plt.rc_context(common.STYLE):
        fig=canvas(height)
        for c,(metric,title) in enumerate([('start_d','Flowering date'),('duration_d','Duration')]):
            ax=axis(fig,(3.4+c*8.1,2.0,7.0,7.6),height,'ab'[c])
            ax.axvline(0,color='#84949D',lw=.9,ls='--')
            for j,(method,_,_) in enumerate(METHODS):
                q=data[data.method.eq(method)&data.en_zone.eq('MDS')&data.metric.eq(metric)].set_index('family').loc[families]
                y=np.arange(4)+(j-2)*.13
                ax.errorbar(q.value,y,xerr=np.vstack([q.value-q.low,q.high-q.value]),fmt='o',ms=3.5,
                    capsize=2,lw=.9,color=colors[j]);plotted.append(q.reset_index().assign(panel='ab'[c]))
            shown=data[data.en_zone.eq('MDS')&data.metric.eq(metric)]
            lo=np.floor(shown.low.min()/5)*5;hi=np.ceil(shown.high.max()/5)*5
            ticks=MaxNLocator(nbins=4,integer=True).tick_values(lo,hi)
            ax.set_xlim(lo,hi);ax.set_xticks(ticks[(ticks>=lo)&(ticks<=hi)])
            ax.set(yticks=range(4),yticklabels=['Linear thermal','RF','MLP','Transformer'] if c==0 else [],
                ylim=(3.6,-.6),xlabel='Regional interaction (d)')
            ax.set_title(title,fontsize=12,pad=13);ax.tick_params(axis='y',length=0);clean(ax,grid='x')
        fig.legend(handles=[Line2D([],[],marker='o',ls='',color=color,label=label) for color,label in zip(colors,method_names)],
            loc='upper center',bbox_to_anchor=(.55,.995),ncol=2,frameon=False,columnspacing=1.)
        _check_labels(fig)
        caption=('Fig. S10. Sensitivity of regional interactions to spatial resampling. Each point is '
            'the Mediterranean South model-minus-beta effect minus the corresponding Atlantic Central '
            'effect, for (a) flowering date and (b) duration. Bands are simultaneous 95% intervals '
            'across 108 declared regional interactions. The same point estimates and observation '
            'locations are retained under whole-weather-cell multipliers and 50/100 km EPSG:3035 '
            'blocks at two diagonal grid origins; origin offsets are in kilometres. Each weather '
            'cell remains intact. These alternative blocks assess sensitivity to neighboring-cell '
            'dependence; they do not estimate an independence distance. The complete regional '
            'families, block counts and intervals accompany the workbook.')
        return common._finish(PUBLICATION,stem,fig,[('plotted_interactions',pd.concat(plotted)),
            ('all_interactions',data)],caption,inputs=[OUT/'verification.json',OUT/'regional_interactions.csv'],
            extra=dict(simultaneous_family=108,all_text_collision_checked=True))


if __name__=='__main__':
    prepare();build_figure();build_sensitivity_figure()
    print((OUT/'summary.json').read_text())
