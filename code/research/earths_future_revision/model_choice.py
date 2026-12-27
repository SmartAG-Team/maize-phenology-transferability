"""Matched-support regional consequences of choosing a phenology model."""
from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plotting import common
from research.iowa_beta_qc.data import ROOT, BASE, sha

FAMILIES=['T','nonlinear_T','residual_RF','residual_MLP','thermal_transformer']
METRICS=['start_d','duration_d','hot_30_d']
ZONES=['ATN','NEM','ALS','CON','ATC','LUS','MDM','PAN','MDN','MDS']
SOURCE=ROOT/'data/simulation_results/iowa_europe_exposure_20261031'
OUT=ROOT/'data/simulation_results/earths_future_revision_20261101/model_choice'


def summarize(records):
    """Summarize identical five-model panels; repeated sequences share a location's weight."""
    if records.duplicated(['u','family']).any():
        raise ValueError('Duplicate sequence/model records')
    groups=records.groupby('u')
    if (set(records.family)!=set(FAMILIES) or not groups.family.nunique().eq(5).all()):
        raise ValueError('Every sequence must retain all five models')
    if not groups[['location_id','en_zone']].nunique().eq(1).all().all():
        raise ValueError('Sequence locations and zones must agree across models')
    if not records.groupby('location_id').en_zone.nunique().eq(1).all():
        raise ValueError('Each location must retain one environmental zone')
    values=records[['start_d','end_d','duration_d','hot_30_d']].to_numpy(float)
    if (not np.isfinite(values).all() or (records.start_d<0).any() or
            (records.duration_d<=0).any() or (records.hot_30_d<0).any() or
            (records.hot_30_d>records.duration_d+1e-8).any() or
            not np.allclose(records.end_d-records.start_d,records.duration_d,atol=1e-8,rtol=0)):
        raise ValueError('Invalid flowering-to-milk window or exposure')
    local=records.groupby(['location_id','en_zone','family']).agg(
        sequences=('u','size'),**{key:(key,'mean') for key in METRICS}).reset_index()
    regional=local.groupby(['en_zone','family']).agg(
        locations=('location_id','size'),sequences=('sequences','sum'),
        **{key:(key,'mean') for key in METRICS}).reset_index()
    overall=local.groupby('family').agg(locations=('location_id','size'),
        sequences=('sequences','sum'),**{key:(key,'mean') for key in METRICS}).reset_index()
    means=pd.concat([regional,overall.assign(en_zone='all')],ignore_index=True)
    beta=means[means.family.eq('nonlinear_T')].set_index('en_zone')
    contrasts=means.copy()
    for key in METRICS:contrasts[key]-=contrasts.en_zone.map(beta[key])
    spreads=[]
    for ensemble,families in [('all_five',FAMILIES),('without_linear',FAMILIES[1:])]:
        panel=records[records.family.isin(families)]
        unit=panel.groupby(['u','location_id','en_zone'])[METRICS].agg(lambda x:x.max()-x.min()).reset_index()
        location=unit.groupby(['location_id','en_zone'])[METRICS].mean().reset_index()
        for zone in ['all',*ZONES]:
            lm=location if zone=='all' else location[location.en_zone.eq(zone)]
            if lm.empty:continue
            regional_means=means[means.en_zone.eq(zone)&means.family.isin(families)]
            for key in METRICS:
                spreads.append(dict(en_zone=zone,ensemble=ensemble,metric=key,locations=len(lm),
                    mean_sequence_range_d=float(lm[key].mean()),
                    range_of_regional_means_d=float(regional_means[key].max()-regional_means[key].min())))
    return dict(location_means=local,regional_means=means,regional_contrasts=contrasts,
        regional_spread=pd.DataFrame(spreads))


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    tables=summarize(pd.read_csv(SOURCE/'unit_exposures.csv.gz'))
    # Independently reproduce the already published historical exposure means.
    for filename,zone in [('overall_exposures.csv','all'),('zone_exposures.csv',None)]:
        old=pd.read_csv(SOURCE/filename)
        if zone:old['en_zone']=zone
        merged=old.merge(tables['regional_means'],on=['en_zone','family'],validate='one_to_one')
        if len(merged)!=len(old):raise ValueError('Historical comparison support changed')
        for key in ['duration_d','hot_30_d']:
            np.testing.assert_allclose(merged[key+'_x'],merged[key+'_y'],atol=1e-10,rtol=0)
    paths=[]
    for name,table in tables.items():
        path=OUT/(name+'.csv');table.to_csv(path,index=False);paths.append(path)
    proof=dict(complete=True,sequences=int(tables['regional_means'].query("en_zone=='all'").sequences.iloc[0]),
        locations=int(tables['regional_means'].query("en_zone=='all'").locations.iloc[0]),
        aggregation='Sequence means within observation location, then equal-location regional means',
        dates='Days after recorded sowing; common sowing dates make between-model differences identical to calendar-date differences',
        interpretation='Descriptive model disagreement under identical historical weather, not observation errors or yield effects',
        source_sha256={str(p):sha(p) for p in [SOURCE/'unit_exposures.csv.gz',SOURCE/'verification.json',
            SOURCE/'overall_exposures.csv',SOURCE/'zone_exposures.csv',BASE/'analysis/day_overall.csv',
            BASE/'analysis/day_en.csv',Path(__file__)]},
        output_sha256={p.name:sha(p) for p in paths},independent_published_exposure_replay=True)
    (OUT/'verification.json').write_text(json.dumps(proof,indent=2)+'\n')
    return tables


def build_figure():
    from .figures import PUBLICATION,canvas,axis
    from .timing_exposure_figures import _check_labels
    tables=prepare();contrasts=tables['regional_contrasts']
    height=18.4
    with plt.rc_context(common.STYLE):
        fig=canvas(height)
        for metric,title,bottom,letter in [('start_d','Flowering date',10.,'a'),
                ('duration_d','Flowering-to-milk duration',1.6,'b')]:
            ax=axis(fig,(1.75,bottom,14.8,6.25),height,letter)
            matrix=contrasts[contrasts.en_zone.ne('all')].pivot(index='en_zone',columns='family',values=metric).loc[ZONES,FAMILIES]
            im=ax.imshow(matrix.to_numpy(),aspect='auto',cmap='RdBu_r',vmin=-20,vmax=20)
            ax.set(yticks=range(len(ZONES)),yticklabels=ZONES,xticks=range(5),
                xticklabels=['Linear\nthermal','Beta\nthermal','RF','MLP','Transformer'])
            ax.set_title(title,fontsize=12,pad=14)
            ax.tick_params(axis='both',length=0)
            for i,row in enumerate(matrix.to_numpy()):
                for j,value in enumerate(row):
                    ax.text(j,i,f'{value:+.1f}'.replace('-','−') if abs(value)>.05 else '0.0',
                        ha='center',va='center',color='white' if abs(value)>12 else '#253C47')
            bar=fig.colorbar(im,cax=fig.add_axes([16.75/19,bottom/height,.32/19,6.25/height]))
            bar.set_ticks([-20,-10,0,10,20]);bar.set_label('Difference from beta (d)')
        _check_labels(fig)
        caption=('Fig. 4. Regional flowering-date and duration differences caused by model choice. '
            '(a) Mean flowering-proxy date and (b) mean flowering-to-milk duration, each minus beta thermal '
            'on identical sequences. Positive values indicate later flowering or longer duration. '
            'All five models use the same 52,669 spatial-test sequences at 4,521 observation locations; '
            'sequences are averaged within location before equal-location regional means. The two panels '
            'share a −20 to +20 d colour scale; cell labels give differences to one decimal place. '
            'These are differences between model predictions under identical historical weather, not '
            'observed date errors. Source-specific flowering criteria remain distinct. Zone codes follow '
            'Fig. S2. Absolute model means, sequence-level ranges and the without-linear sensitivity '
            'on identical support accompany the workbook.')
        return common._finish(PUBLICATION,'fig4',fig,list(tables.items()),caption,
            inputs=[OUT/'verification.json',OUT/'regional_means.csv',OUT/'regional_contrasts.csv',Path(__file__)],
            extra=dict(revision='earths_future_revision_20261101',panels=2,
                all_text_collision_checked=True,comparison='Each model minus beta on identical sequence/location support'))


if __name__=='__main__':
    prepare()
    print((OUT/'verification.json').read_text())
