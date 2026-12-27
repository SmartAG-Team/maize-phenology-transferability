"""Matched residual MLP on a frozen linear thermal base, isolated from prior fits."""
from __future__ import annotations
from copy import deepcopy
import time
import numpy as np
import torch
from model.common.features import _event
from model.common.schema import N_STAGES
from model.prediction import _predict_artifact
from simulation.common.observations import _admit,_effective_ids
from simulation.common.selection import _extended_selection
from simulation.common.thermal import _thermal_fit


def residual_data(cache,dates,visits,joint_weight,teacher,response,curvature):
    ids=_effective_ids(dates,visits,joint_weight)
    k=np.asarray(curvature)
    if response=='linear':
        if not np.all(k==1.):raise ValueError('Linear response requires unit curvature')
        k=1.
    elif k.ndim==1:k=k[ids]
    features=_event(cache['raw'],cache['lengths'],cache['context'],ids,teacher[ids],response,k)
    good=np.isfinite(features).all(2)
    finite=features[good]
    mean=finite.mean(0) if len(finite) else np.zeros(features.shape[2])
    scale=finite.std(0).clip(.05) if len(finite) else np.ones(features.shape[2])
    x=np.zeros((len(cache['raw']),N_STAGES,features.shape[2]),np.float32)
    valid=np.zeros((len(cache['raw']),N_STAGES),bool)
    x[ids],valid[ids]=np.nan_to_num(features),good
    return ids,x,valid,mean,scale


def linear_teachers(cache,dates,visits,joint_weight,steps,seed):
    """Same excluded-group allocation/selection policy as beta teachers, linear response."""
    ids=_effective_ids(dates,visits,joint_weight);u=cache['units'].set_index('u')
    blocks=sorted(u.loc[ids,'block'].astype(str).unique())
    prediction=np.full((len(cache['raw']),N_STAGES),np.nan);receipts=[]
    if len(blocks)<2:
        return prediction,[dict(fit_blocks=[],held_blocks=blocks,status='no_excluded_block_teacher_possible')]
    np.random.default_rng(seed).shuffle(blocks)
    assignment={block:i%min(3,len(blocks)) for i,block in enumerate(blocks)}
    for group in sorted(set(assignment.values())):
        held=ids[u.loc[ids,'block'].astype(str).map(assignment).to_numpy()==group]
        train=np.setdiff1d(ids,held)
        dd,vv=dates[dates.u.isin(train)],visits[visits.u.isin(train)]
        remaining=np.array(sorted(u.loc[train,'block'].astype(str).unique()),dtype=object)
        np.random.default_rng(seed+1000+group).shuffle(remaining)
        tune_blocks=set(remaining[:max(1,int(np.ceil(.2*len(remaining))))]) if len(remaining)>1 else set()
        tuning=train[u.loc[train,'block'].astype(str).isin(tune_blocks).to_numpy()]
        fitting=np.setdiff1d(train,tuning)
        if len(tuning):
            _,_,count,trials=_thermal_fit(cache,dd[dd.u.isin(fitting)],vv[vv.u.isin(fitting)],
                'linear',1.,joint_weight,steps,seed+group,
                (dd[dd.u.isin(tuning)],vv[vv.u.isin(tuning)]))
            status='nested_source_validation'
        else:
            count,trials,status=int(steps),[],'single_remaining_group_predeclared_budget'
        model,_,_,_=_thermal_fit(cache,dd,vv,'linear',1.,joint_weight,count,seed+group,fixed=True)
        prediction[held]=_predict_artifact(model,cache['raw'],cache['lengths'],cache['context'],cache['units'],held,True)
        receipts.append(dict(fit_blocks=sorted(u.loc[train,'block'].astype(str).unique()),
            held_blocks=sorted(u.loc[held,'block'].astype(str).unique()),fit_units=train.tolist(),held_units=held.tolist(),
            selection_fit_units=fitting.tolist(),selection_tune_units=tuning.tolist(),
            selection_fit_blocks=sorted(u.loc[fitting,'block'].astype(str).unique()),selection_tune_blocks=sorted(tune_blocks),
            response='linear',curvature=1.,selected_steps=int(count),selection_candidates=trials,
            declared_max_updates=int(steps),selection_status=status,baseline_family='T',status='excluded_block'))
        print(f'linear_teacher fold={group} held={len(held)} updates={count}',flush=True)
    return prediction,receipts

from model.common.observation import OrderedStageLink
from model.common.state import _state
from model.mlp.model import _mlp
from simulation.common.objectives import _link_probability,range_nll
from simulation.common.observations import _weights
from simulation.common.selection import _candidates,_selection

def fit_residual(kind, cache, dates, visits, joint_weight, teacher, base, steps, seed, tune=None, fixed=False, teacher_curvature=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    if teacher_curvature is None:
        teacher_curvature = np.full(len(cache['raw']), base['curvature'])
    ids, x, valid, mean, scale = residual_data(cache, dates, visits, joint_weight, teacher, base['response'], teacher_curvature)
    link = OrderedStageLink()
    best, history = (None, [])
    model = _mlp(x.shape[2])
    optim = torch.optim.AdamW(list(model.parameters()) + list(link.parameters()), lr=0.003, weight_decay=0.001)
    dw, vw = (_weights(dates), _weights(visits, True))
    for step in range(steps + 1):
        if step:
            dq = dates.iloc[rng.choice(len(dates), min(256, max(32, len(dates))), replace=True, p=dw)] if len(dates) else dates
            vq = visits.iloc[rng.choice(len(visits), min(128, max(32, len(visits))), replace=True, p=vw)] if len(visits) and joint_weight > 0 else visits.iloc[:0]
            ii = np.unique(np.r_[dq.u.to_numpy(int), vq.u.to_numpy(int)])
            correction = model(torch.tensor((x[ii] - mean) / scale, dtype=torch.float32)).squeeze(-1)
            p = torch.tensor(np.nan_to_num(teacher[ii]), dtype=torch.float32) + correction * torch.tensor(valid[ii])
            p = torch.cummax(p.clamp_min(0), dim=1).values + torch.arange(N_STAGES) * 0.001
            row = {u: i for i, u in enumerate(ii)}
            loss = p.sum() * 0
            if len(dq):
                prediction = p[torch.tensor(dq.u.map(row).to_numpy()), torch.tensor(dq['head'].to_numpy())]
                loss = loss + (prediction - torch.tensor(dq.observed.to_numpy(), dtype=torch.float32)).abs().mean() / 10
            if len(vq):
                pp = _link_probability(link, p[torch.tensor(vq.u.map(row).to_numpy())], vq)
                loss = loss + joint_weight * range_nll(pp, vq._lo.to_numpy(), vq._hi.to_numpy()).mean() + link.penalty()
            loss = loss + 0.001 * (p[:, :-1] - p[:, 1:]).clamp_min(0).mean()
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite mixed residual MLP loss')
            optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(link.parameters()), 5)
            optim.step()
        if fixed and step == steps or (not fixed and step in _candidates(steps)):
            artifact = dict(kind='MLP', state=_state(model), mean=mean, scale=scale, base=base)
            key, result = ((0.0, 0.0), {}) if tune is None else _selection(artifact, link, cache, *tune, joint_weight)
            history.append(dict(step=step, **result))
            if not fixed and steps >= 80:
                print(f"joint_select linear_MLP budget={steps} updates={step} loss={result.get('combined_selection_loss')} invalid={result.get('invalid_fraction')}", flush=True)
            if best is None or key < best[0]:
                best = (key, artifact, _state(link), step)
    return (best[1], best[2], best[3], history)


def fit_bundle(data,train_ids,tune_ids,base,selected_steps,*,steps=320,seed=17):
    """Select a new correction on source groups and retain the immutable final linear base."""
    started=time.monotonic();torch.set_num_threads(2)
    if base.get('kind')!='thermal' or base.get('response')!='linear':
        raise ValueError('A frozen linear thermal base is required')
    if steps<0 or not np.array_equal(data.units.u,np.arange(len(data.raw))):
        raise ValueError('Nonnegative budget and aligned contiguous units required')
    train_ids=np.unique(np.asarray(train_ids,int));tune_ids=np.unique(np.asarray(tune_ids,int))
    indexed=data.units.set_index('u')
    if set(train_ids)&set(tune_ids) or set(indexed.loc[train_ids,'block'])&set(indexed.loc[tune_ids,'block']):
        raise ValueError('Fitting/tuning units or groups overlap')
    td,tv=_admit(data.dates,data.visits,train_ids,data.lengths,data.units)
    vd,vv=_admit(data.dates,data.visits,tune_ids,data.lengths,data.units)
    sd,sv=_admit(data.dates,data.visits,np.union1d(train_ids,tune_ids),data.lengths,data.units)
    cache=dict(raw=np.asarray(data.raw,np.float32),lengths=np.asarray(data.lengths,int),
        context=np.asarray(data.context,np.float32),units=data.units,progress={})
    selected_t,_,_,_=_thermal_fit(cache,td,tv,'linear',1.,.25,int(selected_steps),seed,fixed=True)
    teacher_train,inner=linear_teachers(cache,td,tv,.25,steps,seed+100)
    teacher_final,final=linear_teachers(cache,sd,sv,.25,steps,seed+200)
    tune=(vd,vv) if len(vd) or len(vv) else None
    selected,extensions,maximum=_extended_selection(
        lambda budget:fit_residual('MLP',cache,td,tv,.25,teacher_train,
            selected_t,budget,seed,tune),steps,'linear_MLP')
    _,_,count,history=selected
    model,_,_,_=fit_residual('MLP',cache,sd,sv,.25,teacher_final,
        deepcopy(base),count,seed,fixed=True)
    effective=_effective_ids(sd,sv,.25)
    receipts=dict(family='linear_MLP',baseline_family='T',baseline_response='linear',
        final_source_units=effective.tolist(),normalization_units=effective.tolist(),
        fitting_units=_effective_ids(td,tv,.25).tolist(),tuning_units=_effective_ids(vd,vv,.25).tolist(),
        joint_weight=.25,seed=int(seed),initial_budget=int(steps),selected_steps=int(count),
        final_selection_budget=int(maximum),budget_extensions=extensions,candidates=history,
        teacher_memberships=dict(inner=inner,final=final),base_selected_steps=int(selected_steps),
        base_weights_frozen=True,feature_response='linear',original_models_refitted=False,
        seconds=float(time.monotonic()-started))
    return dict(model=model,receipts=receipts)
