"""Two-model cold-response diagnostics from unchanged held-out schedules."""
from __future__ import annotations
import argparse
import calendar
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from data_paths import dataset_file
from model.common.schema import STAGES
from simulation.common.data import BASE, ROOT, load_dataset
from simulation.runner import design
from .two_model_config import HIST, TRIAL, OUT as SELECTED_EVIDENCE, FAMILIES
from research.earths_future_revision.two_model_statistics import _cluster_means

OUT = SELECTED_EVIDENCE / 'cold_diagnostics'
PROTOCOLS = ('spatial', 'temporal_2011')
MODELS = ('linear', 'residual')
SEED = 20261115
BINS = [-100, 10, 12, 14, 16, 18, 20, 100]
PHASES = (('sowing_emergence', None, 'VE'), ('milk_maturity', 'R3', 'R6'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bounds(values, alpha=.05):
    a = np.asarray(values, float)
    a = a[np.isfinite(a)]
    return tuple(np.quantile(a, [alpha / 2, 1 - alpha / 2])) if len(a) else (np.nan, np.nan)


def interval_mean(prefix, ids, start, end):
    """Independent piecewise-constant weather integral; no window clipping."""
    ids, start, end = np.asarray(ids, int), np.asarray(start, float), np.asarray(end, float)
    horizon = prefix.shape[1] - 1
    valid = np.isfinite(start) & np.isfinite(end) & (start >= 0) & (end <= horizon) & (end > start)
    result = np.full(len(ids), np.nan)
    rows = np.flatnonzero(valid)
    def integral(t):
        day = np.floor(t).astype(int)
        after = np.minimum(day + 1, horizon)
        return prefix[ids[rows], day] + (t - day) * (
            prefix[ids[rows], after] - prefix[ids[rows], day])
    result[rows] = (integral(end[rows]) - integral(start[rows])) / (end[rows] - start[rows])
    return result


def residualize(matrix, groups):
    """Alternating projections onto the complement of two fixed-effect spaces."""
    result = np.asarray(matrix, float).copy()
    codes = [pd.factorize(g, sort=True)[0] for g in groups]
    for _ in range(500):
        previous = result.copy()
        for code in codes:
            count = np.bincount(code)
            total = np.zeros((len(count), result.shape[1]))
            np.add.at(total, code, result)
            result -= (total / count[:, None])[code]
        if np.max(abs(result - previous), initial=0.) < 1e-9:
            return result
    raise ValueError('Fixed-effect projections did not converge')


def fixed_effect_fit(frame, temperature):
    """Descriptive location/year FE fit; weather-cell cluster-robust intervals."""
    q = frame[np.isfinite(frame[temperature])].copy()
    y = np.column_stack([q.linear_error, q.residual - q.linear,
                         q.residual_error])
    temp = q[temperature].to_numpy()
    x = np.column_stack([np.maximum(15 - temp, 0), np.maximum(temp - 15, 0), q.sowing_doy])
    transformed = residualize(np.c_[x, y], [q.location_id, q.year])
    x, y = transformed[:, :3], transformed[:, 3:]
    coef = np.linalg.lstsq(x, y, rcond=None)[0]
    residual = y - x @ coef
    bread = np.linalg.pinv(x.T @ x)
    cluster, cells = pd.factorize(q.weather_cell, sort=True)
    rows = []
    for j, target in enumerate(('linear_error', 'ml_correction', 'residual_error')):
        scores = np.zeros((len(cells), x.shape[1]))
        np.add.at(scores, cluster, x * residual[:, j, None])
        covariance = bread @ (scores.T @ scores) @ bread
        covariance *= len(cells) / max(1, len(cells) - 1)
        se = np.sqrt(np.maximum(np.diag(covariance), 0))
        control_residual = y[:, j] - x[:, 2:] @ np.linalg.lstsq(x[:, 2:], y[:, j], rcond=None)[0]
        partial = 1 - np.sum(residual[:, j] ** 2) / np.sum(control_residual ** 2)
        for k, name in enumerate(('cold_deficit_below15', 'warm_excess_above15', 'sowing_doy')):
            rows.append(dict(target=target, predictor=name, coefficient=coef[k, j],
                low=coef[k, j] - 1.96 * se[k], high=coef[k, j] + 1.96 * se[k],
                temperature_partial_r2=partial, observations=len(q), locations=q.location_id.nunique(),
                weather_cells=len(cells), temperature_definition=temperature))
    return rows



def self_checks():
    prefix = np.array([[0., 10., 30., 60.]])
    assert interval_mean(prefix, [0], [.5], [2.5]).item() == 20.
    assert np.isnan(interval_mean(prefix, [0], [-1.], [2.]).item())
    site = np.repeat(['a', 'b', 'c'], 5)
    year = np.tile(np.arange(5), 3)
    x = np.array([1., 3., 1., 6., 2., 3., 1., 5., 2., 3., 4., 2., 1., 3., 6.])
    y = 2 * x + np.repeat([7., -3., 20.], 5) + np.tile([2., 5., -1., 4., 0.], 3)
    z = residualize(np.c_[x, y], [site, year])
    assert abs(np.linalg.lstsq(z[:, :1], z[:, 1], rcond=None)[0].item() - 2) < 1e-10


def sources():
    from simulation.common.shared_data import table_paths
    from simulation.common.weather_store import store_path
    paths = [Path(__file__), Path(__file__).with_name('two_model_cold_response.py'),
        dataset_file(BASE, 'manifest.json'), dataset_file(BASE, 'native_inputs.npz'),
        *table_paths().values(), store_path('historical'), HIST / 'day_predictions.csv.gz',
        ROOT / 'data/simulation_results/earths_future_revision_20261101/observations/target_definitions.csv.gz']
    for case in design():
        if case.protocol in ('spatial', 'temporal'):
            paths += [BASE/'fits'/case.name/name for name in ('complete.json','stage_schedules.npz')]
            paths += [TRIAL/'fits'/case.name/name for name in ('complete.json','stage_schedules.npz','bundle.pkl')]
    paths += [ROOT/name for name in ('model/common/features.py','model/mlp/model.py',
        'model/common/schedules.py','model/linear_thermal/model.py','model/common/thermal.py',
        'model/common/reference.py','model/common/reference_parameters.json',
        'code/research/earths_future_revision/two_model_statistics.py')]
    return sorted(set(Path(p) for p in paths if Path(p).is_file()))


def extract():
    data = load_dataset()
    units = data.units.copy()
    units['location_id'] = [f'{s}:{a:.6f}:{b:.6f}' for s, a, b in
                            units[['source', 'latitude', 'longitude']].itertuples(index=False, name=None)]
    units['sowing_doy'] = pd.to_datetime(units.sowing_date).dt.dayofyear
    daily = data.raw[:, :, :2].mean(axis=2, dtype=np.float64)
    prefix = np.pad(daily.cumsum(axis=1), ((0, 0), (1, 0)))
    early = daily[:, :30].mean(axis=1)
    late_fixed = daily[:, 120:150].mean(axis=1)
    targets = pd.read_csv(ROOT / 'data/simulation_results/earths_future_revision_20261101/observations/target_definitions.csv.gz')
    native = targets[targets.source.eq('DWD') & targets.chronology_unchanged].copy()
    if native.duplicated(['u', 'stage']).any():
        raise ValueError('Repeated native DWD event identity')
    observed = native.pivot(index='u', columns='stage', values='elapsed_days').reindex(units.u)
    events, phases, support = [], [], []
    for protocol in PROTOCOLS:
        schedules = {name: np.full((len(units), len(STAGES)), np.nan) for name in MODELS}
        cases = np.full(len(units), '', dtype=object)
        seen = np.zeros(len(units), bool)
        for case in design():
            label = case.protocol + (f'_{case.cutoff}' if case.protocol == 'temporal' else '')
            if label != protocol:
                continue
            original, trial = BASE / 'fits' / case.name, TRIAL / 'fits' / case.name
            for folder in (original, trial):
                receipt = json.loads((folder / 'complete.json').read_text())
                for name in (('stage_schedules.npz', 'bundle.pkl') if folder == trial else ('stage_schedules.npz',)):
                    assert sha(folder / name) == receipt['files'][name], (folder, name)
            with np.load(original / 'stage_schedules.npz') as a, np.load(trial / 'stage_schedules.npz') as b:
                ids = a['u'].astype(int)
                assert not seen[ids].any()
                at = pd.Index(b['u']).get_indexer(ids)
                assert (at >= 0).all()
                assert np.array_equal(a['stage_order'], STAGES) and np.array_equal(b['stage_order'], STAGES)
                schedules['linear'][ids] = a['T']
                schedules['residual'][ids] = b['linear_MLP'][at]
                cases[ids], seen[ids] = case.name, True
            print('READ', protocol, case.name, len(ids), flush=True)
        for stage in ('VE', 'R3', 'R6'):
            head = STAGES.index(stage)
            ids = np.flatnonzero(seen & np.isfinite(observed[stage].to_numpy()))
            q = units.iloc[ids][['u', 'location_id', 'source', 'weather_cell', 'year', 'en_zone',
                               'latitude', 'longitude', 'sowing_doy', 'mat_c', 'dtr_c']].copy()
            q['protocol'], q['stage'], q['case'] = protocol, stage, cases[ids]
            q['observed'] = observed[stage].to_numpy()[ids]
            q['early_temperature'] = early[ids]
            q['local_temperature'] = interval_mean(prefix, ids, np.maximum(0, q.observed.to_numpy() - 30), q.observed)
            q['fixed_late_temperature'] = late_fixed[ids]
            for name in MODELS:
                q[name] = schedules[name][ids, head]
                q[name + '_error'] = q[name] - q.observed
            q['temperature'] = q.early_temperature if stage == 'VE' else q.local_temperature
            events.append(q)
        for name, start_stage, end_stage in PHASES:
            start = np.zeros(len(units)) if start_stage is None else observed[start_stage].to_numpy()
            end = observed[end_stage].to_numpy()
            eligible = seen & np.isfinite(start) & np.isfinite(end) & (start >= 0) & (end > start) & (end <= daily.shape[1])
            ids = np.flatnonzero(eligible)
            q = units.iloc[ids][['u', 'location_id', 'source', 'weather_cell', 'year', 'en_zone',
                               'latitude', 'longitude', 'sowing_doy', 'mat_c', 'dtr_c']].copy()
            q['protocol'], q['phase'], q['case'] = protocol, name, cases[ids]
            q['observed_start'], q['observed_end'] = start[ids], end[ids]
            q['observed'] = end[ids] - start[ids]
            q['phase_temperature'] = interval_mean(prefix, ids, start[ids], end[ids])
            q['local_temperature'] = interval_mean(prefix, ids, np.maximum(0, end[ids] - 30), end[ids])
            q['early_temperature'], q['fixed_late_temperature'] = early[ids], late_fixed[ids]
            q['temperature'] = q.early_temperature if name.startswith('sowing_') else q.local_temperature
            for model in MODELS:
                model_start = np.zeros(len(ids)) if start_stage is None else schedules[model][ids, STAGES.index(start_stage)]
                model_end = schedules[model][ids, STAGES.index(end_stage)]
                q[model + '_start'], q[model + '_end'] = model_start, model_end
                q[model] = model_end - model_start
                q[model + '_error'] = q[model] - q.observed
            support.append(dict(protocol=protocol, phase=name, observed_sequences=len(q),
                two_model_sequences=int(np.isfinite(q[list(MODELS)]).all(axis=1).sum())))
            phases.append(q)
    events, phases = pd.concat(events, ignore_index=True), pd.concat(phases, ignore_index=True)
    for name, frame in [('event_records', events), ('phase_records', phases),
                        ('support', pd.DataFrame(support))]:
        frame.to_csv(OUT / (name + ('.csv.gz' if name.endswith('records') else '.csv')), index=False)
    return events, phases


def summarize(frame, replicates=4000):
    q = frame[np.isfinite(frame[list(MODELS)]).all(axis=1) & np.isfinite(frame.temperature)].copy()
    if not len(q): return {}
    linear, residual, obs = [q[k].to_numpy(float) for k in (*MODELS, 'observed')]
    e0, e1 = linear-obs, residual-obs
    metrics = dict(linear_mae=abs(e0), residual_mae=abs(e1), linear_bias=e0, residual_bias=e1,
        ml_correction=residual-linear, ml_gain=abs(e0)-abs(e1), mean_temperature=q.temperature.to_numpy(),
        observed_duration=obs, linear_duration=linear, residual_duration=residual,
        residual_tie=(residual==0).astype(float))
    point, boot, cells = _cluster_means(q,np.column_stack(list(metrics.values())),replicates=replicates,seed=SEED)
    result = dict(records=len(q),locations=q.location_id.nunique(),weather_cells=cells,
        bootstrap_draws=replicates,descriptive=cells<30 or len(q)<100)
    for i,key in enumerate(metrics):
        lo,hi=bounds(boot[:,i]);result.update({key:point[i],key+'_low':lo,key+'_high':hi})
    return result


def analyse(events, phases):
    grouped, binned, regressions = [], [], []
    for kind, frame, key in [('event', events, 'stage'), ('phase', phases, 'phase')]:
        for (protocol, label), q in frame.groupby(['protocol', key], sort=True):
            for group, mask in [('all', np.ones(len(q), bool)), ('below10C', q.temperature.lt(10)), ('below15C', q.temperature.lt(15)),
                                ('atleast15C', q.temperature.ge(15))]:
                row = summarize(q.loc[mask], replicates=4000)
                if row:
                    grouped.append(dict(kind=kind, protocol=protocol, target=label, group=group, **row))
            if (kind == 'event' and label in ('VE', 'R1', 'R6')) or (
                    kind == 'phase' and label in ('sowing_emergence', 'milk_maturity', 'flowering_maturity')):
                groups = pd.cut(q.temperature, BINS, right=False)
                for interval, local in q.groupby(groups, observed=True):
                    if len(local) < 10:
                        continue
                    row = summarize(local, replicates=1000)
                    binned.append(dict(kind=kind, protocol=protocol, target=label,
                        temperature_lower=interval.left, temperature_upper=interval.right, **row))
            print('SUMMARIZED', kind, protocol, label, flush=True)
    for (protocol, phase), q in phases.groupby(['protocol', 'phase']):
        if phase not in ('sowing_emergence', 'milk_maturity'):
            continue
        q = q[np.isfinite(q[list(MODELS)]).all(axis=1)].copy()
        for temperature in ('temperature', 'phase_temperature',
                            *(['fixed_late_temperature'] if phase == 'milk_maturity' else [])):
            rows = fixed_effect_fit(q, temperature)
            regressions += [dict(protocol=protocol, phase=phase, **r) for r in rows]
    pd.DataFrame(grouped).to_csv(OUT / 'grouped_results.csv', index=False)
    pd.DataFrame(binned).to_csv(OUT / 'temperature_profiles.csv', index=False)
    pd.DataFrame(regressions).to_csv(OUT / 'within_location_year_regressions.csv', index=False)
    return pd.DataFrame(grouped)


def winter_tables(phases, replicates=4000):
    """Account for gain in next-calendar-year cases without a causal claim."""
    q0 = phases[np.isfinite(phases[list(MODELS)]).all(axis=1)].copy()
    accounting, predictions, distributions = [], [], []
    for (protocol, phase), q in q0.groupby(['protocol','phase']):
        cutoff = 10 if phase == 'sowing_emergence' else 15
        for group, b in [('all',q), ('cold',q[q.temperature < cutoff])]:
            if b.empty: continue
            boundary = np.array([366 if calendar.isleap(int(y)) else 365 for y in b.year])+1-b.sowing_doy
            for model in ('observed',*MODELS):
                v=b[model]
                distributions.append(dict(protocol=protocol,phase=phase,group=group,model=model,
                    records=len(b),mean=v.mean(),median=v.median(),sd=v.std(),
                    q05=v.quantile(.05),q25=v.quantile(.25),q75=v.quantile(.75),
                    q95=v.quantile(.95),q99=v.quantile(.99),
                    next_calendar_year_percent=100*np.mean(b[model+'_end']>=boundary)))
            if phase!='milk_maturity': continue
            for model,family in [('linear','T'),('residual','linear_MLP')]:
                predictions.append(dict(protocol=protocol,group=group,family=family,records=len(b),
                    next_year_cases=int((b[model+'_end']>=boundary).sum()),
                    next_year_percent=100*np.mean(b[model+'_end']>=boundary),
                    observed_next_year_cases=int((b.observed_end>=boundary).sum())))
            tail=(b.linear_end>=boundary).to_numpy()
            gain=(abs(b.linear_error)-abs(b.residual_error)).to_numpy()
            point,draws,cells=_cluster_means(b,np.c_[gain,gain*tail],replicates=replicates,seed=SEED)
            with np.errstate(divide='ignore',invalid='ignore'):
                shares=100*draws[:,1]/draws[:,0]
            lo,hi=bounds(shares)
            for category,mask in [('linear_next_year',tail),('linear_same_year',~tail)]:
                local=b.loc[mask];contribution=np.sum(gain[mask])/len(b)
                accounting.append(dict(protocol=protocol,phase=phase,group=group,category=category,
                    sequences=len(local),sequence_percent=100*np.mean(mask),
                    linear_mae=abs(local.linear_error).mean(),residual_mae=abs(local.residual_error).mean(),
                    mean_gain=local.linear_error.abs().mean()-local.residual_error.abs().mean(),
                    contribution_to_phase_mae_gain=contribution,total_phase_mae_gain=point[0],
                    share_of_phase_mae_gain_percent=100*contribution/point[0],
                    share_low=lo if category=='linear_next_year' else 100-hi,
                    share_high=hi if category=='linear_next_year' else 100-lo))
    return pd.DataFrame(accounting),pd.DataFrame(predictions),pd.DataFrame(distributions)


def prepare(force=False):
    """Cache verified two-model diagnostics and saved-model response experiments."""
    OUT.mkdir(parents=True,exist_ok=True)
    before={str(p.relative_to(ROOT)):sha(p) for p in sources()}
    proof_path=OUT/'verification.json'
    if proof_path.is_file() and not force:
        proof=json.loads(proof_path.read_text())
        if (proof.get('complete') and proof.get('source_sha256')==before and
                all((OUT/name).is_file() and sha(OUT/name)==digest
                    for name,digest in proof.get('output_sha256',{}).items())):
            return {name:pd.read_csv(OUT/filename) for name,filename in proof['tables'].items()}
    self_checks()
    events,phases=extract()
    analyse(events,phases)
    accounting,predictions,distributions=winter_tables(phases)
    for name,frame in [('winter_carryover_accounting',accounting),('winter_predictions',predictions),
                       ('phase_prediction_distributions',distributions)]:
        frame.to_csv(OUT/(name+'.csv'),index=False)
    from .two_model_cold_response import run
    run()
    summary=dict(complete=True,published_families=list(FAMILIES),new_fitting=False,
        native_source='Unchanged DWD dated emergence, milk and black-point maturity events',
        comparison='Paired finite Linear thermal and Residual ML schedules; other models do not affect eligibility',
        temperatures='Mean Tmin/Tmax; first30d after sowing and final30d before observed maturity',
        phases=['sowing-to-emergence','milk-to-maturity'],
        diagnostics='Exploratory post-fit errors, calendar-year carryover, paired temperature replay and feature-path attribution',
        bootstrap='Whole weather cells;4000 grouped draws and1000 profile draws; pointwise95% intervals conditional on fitted models',
        fixed_effects='Location and year effects, sowing-day control; cluster-robust asymptotic95% intervals',
        exposure_scope='Milk-to-maturity occurs after the primary flowering-to-milk exposure window; this diagnostic does not attribute exposure-error gains',
        biological_scope='Saved-model behavior; physiological development rates were not measured')
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    after={str(p.relative_to(ROOT)):sha(p) for p in sources()}
    if before!=after: raise ValueError('Cold-diagnostic input evidence changed during computation')
    filenames={p.stem:p.name for p in sorted(OUT.glob('*.csv'))}
    outputs={p.name:sha(p) for p in sorted(OUT.iterdir())
             if p.is_file() and (p.name.endswith(('.csv','.csv.gz')) or p.name in ('summary.json','counterfactual_verification.json'))}
    proof=dict(complete=True,published_families=list(FAMILIES),source_sha256=before,
        output_sha256=outputs,tables=filenames,new_fitting=False,self_checks_passed=True)
    proof_path.write_text(json.dumps(proof,indent=2)+'\n')
    return {name:pd.read_csv(OUT/filename) for name,filename in filenames.items()}


if __name__=='__main__':
    prepare()











