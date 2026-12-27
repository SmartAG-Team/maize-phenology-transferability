"""One consolidated comparison of recorded flowering, milk and duration targets."""
from pathlib import Path
import json
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from data_paths import dataset_file
from research.iowa_beta_qc.data import BASE,sha
from research.iowa_beta_qc.day_metrics import clustered_estimates
from model.common.schema import FAMILIES
from plotting import common
from .timing_exposure import OUT


def window_discrepancies(s0,d0,s1,d1):
    s0,d0,s1,d1=[np.asarray(x,float) for x in [s0,d0,s1,d1]]
    if len({x.shape for x in [s0,d0,s1,d1]})!=1 or not np.isfinite(np.c_[s0,d0,s1,d1]).all():
        raise ValueError('Aligned finite stage windows required')
    if (s0<0).any() or (s1<0).any() or (d0<=0).any() or (d1<=0).any():
        raise ValueError('Positive stage windows required')
    return dict(flowering=s1-s0,milk=(s1+d1)-(s0+d0),duration=d1-d0)


def prepare_scores():
    source=OUT/'recorded_window_contributions.csv.gz'
    units_path=dataset_file(BASE,'units.csv.gz')
    proof_path=OUT/'window_prediction_verification.json'
    target=OUT/'window_prediction_scores.csv'
    inputs={str(p):sha(p) for p in [source,units_path,Path(__file__)]}
    if proof_path.exists() and target.exists():
        old=json.loads(proof_path.read_text())
        if old.get('complete') and old.get('source_sha256')==inputs and old['output_sha256'].get(target.name)==sha(target):
            return pd.read_csv(target)
    records=pd.read_csv(source,usecols=['u','protocol','threshold_c','family1','s0','d0','s1','d1'])
    records=records[records.threshold_c.eq(30)]
    assert not records.duplicated(['u','protocol','family1']).any()
    assert records.groupby(['protocol','u']).family1.nunique().eq(5).all()
    units=pd.read_csv(units_path)
    units['location_id']=[f'{s}:{lat:.6f}:{lon:.6f}' for s,lat,lon in
        units[['source','latitude','longitude']].itertuples(index=False,name=None)]
    records=records.merge(units[['u','location_id','weather_cell']],on='u',how='left',validate='many_to_one')
    assert not records.location_id.isna().any()
    rows=[]
    for (protocol,family),q in records.groupby(['protocol','family1']):
        discrepancies=window_discrepancies(q.s0,q.d0,q.s1,q.d1)
        frame=q[['location_id','weather_cell']].copy()
        for key,value in discrepancies.items():frame[key]=abs(value)
        local=frame.groupby(['location_id','weather_cell'])[['flowering','milk','duration']].mean().reset_index()
        stats=clustered_estimates(local,local[['flowering','milk','duration']].to_numpy(),replicates=2000)
        for metric,stat in zip(['flowering','milk','duration'],stats):
            rows.append(dict(protocol=protocol,family=family,metric=metric,
                sequences=len(q),observation_locations=len(local),**stat))
    result=pd.DataFrame(rows);result.to_csv(target,index=False)
    proof=dict(complete=True,source_sha256=inputs,output_sha256={target.name:sha(target)},
        interpretation='Absolute discrepancies from recorded flowering/milk dates and their duration, not proof of exact biological onsets',
        aggregation='Equal observation-location means; 2000 weather-cell bootstrap resamples; same sequence support across five models within protocol',
        support=records.groupby('protocol').u.nunique().to_dict())
    proof_path.write_text(json.dumps(proof,indent=2)+'\n')
    return result


def build():
    from .figures import canvas,axis,export
    from .timing_exposure_figures import _check_labels
    scores=prepare_scores()
    names=['Linear thermal','Beta thermal','RF','MLP','Transformer']
    height=11.5
    upper=float(np.ceil(scores.high.max()/5)*5)
    with plt.rc_context(common.STYLE):
        fig=canvas(height)
        for i,(metric,label) in enumerate([('flowering','Flowering date'),('milk','Milk date'),('duration','Duration')]):
            ax=axis(fig,(3.7+i*5.1,2.05,4.5,7.1),height,'abc'[i])
            for protocol,offset,marker in [('spatial',-.13,'o'),('temporal_2011',.13,'s')]:
                q=scores[(scores.metric==metric)&scores.protocol.eq(protocol)].set_index('family').loc[list(FAMILIES)]
                for j,family in enumerate(FAMILIES):
                    row=q.loc[family];color=common.MODEL_COLORS[family]
                    ax.errorbar(row.value,j+offset,xerr=[[row.value-row.low],[row.high-row.value]],
                        fmt=marker,color=color,ms=4.5,mfc=color if protocol=='spatial' else 'white',capsize=2,lw=1)
            ax.set(xlim=(0,upper),xticks=np.arange(0,upper+.1,5),ylim=(4.6,-.6),
                yticks=range(5),yticklabels=names if i==0 else [],xlabel='Discrepancy (d)')
            ax.set_title(label,fontsize=12,pad=12)
            ax.spines[['top','right']].set_visible(False)
            ax.grid(axis='x',color='#E1E7EB',lw=.6)
        fig.legend(handles=[Line2D([],[],marker='o',ls='',color='#58717E',label='Spatial'),
            Line2D([],[],marker='s',mfc='white',ls='',color='#58717E',label='Later years')],
            loc='upper center',bbox_to_anchor=(.57,1.0),ncol=2,frameon=False)
        _check_labels(fig)
        caption=(
            'Fig. 12. Agreement of predicted key-stage dates and duration with recorded windows. '
            '(a) Flowering-proxy date, (b) milk date and (c) flowering-to-milk duration. '
            'Points show mean absolute discrepancies in days for all five model structures; '
            'filled circles denote spatial validation and hollow squares the later-year test. '
            'All models share 22,887 spatial and 7,593 later-year recorded-window sequences. '
            'Sequence errors are averaged within observation location before equal-location aggregation; '
            'whiskers are pointwise 95% weather-cell bootstrap intervals (2,000 resamples), conditional '
            'on saved predictions. The two validation designs retain different populations and should '
            'not be interpreted as an isolated effect of time or warming. Recorded flowering and milk '
            'dates receive the same treatment across sources, retaining the biological qualifications '
            'in Section 2.2; this is recorded-window agreement, not validation of identical biological '
            'onsets. Observation-operator and calibration diagnostics are supplementary.')
        return export('fig12',fig,[('all_stage_window_scores',scores)],caption,
            [OUT/'window_prediction_verification.json',OUT/'window_prediction_scores.csv',Path(__file__)],
            panels=3,all_text_collision_checked=True,recorded_date_comparison=True)


if __name__=='__main__':
    print(prepare_scores().to_string(index=False))
