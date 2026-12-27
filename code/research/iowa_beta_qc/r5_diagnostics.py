"""Post-fit R5 endpoint diagnosis and global R6-threshold sensitivity.

Frozen checkpoints and weather are read without modification. Parameter profiles
are descriptive interventions, with no parameter selection from test records.
"""
from pathlib import Path
import argparse, json, pickle
import numpy as np
import pandas as pd
import torch
from data_paths import ROOT, dataset_file, release_directory
from simulation.common.data import load_dataset, BASE, checkpoint_path
from simulation.common.metrics import stage_interval_error
from simulation.common.observations import _admit, _weights
from model.common.schema import FAMILIES, STAGES
from model.common.schedules import _progress, _crossings
from model.api import load
from model.common.observation import OrderedStageLink
from model.common.state import _load_state
from simulation.common.objectives import range_nll
from simulation.provenance import sha

def evidence_inputs(base):
    """Bind the diagnostic to its code, cohort, forcing and fitted schedules."""
    paths = [Path(__file__).resolve()]
    paths += [dataset_file(base, name) for name in
              ['manifest.json', 'units.csv.gz', 'labels.csv.gz', 'dates.csv.gz', 'visits.csv.gz']]
    paths += [ROOT / name for name in
              ['data/other/shared_data_manifest.json', 'data/other/weather_manifest.json',
               'data/phen_ob/site.csv', 'data/phen_ob/phen_ob.csv.gz',
               'data/weather/historical.h5',
               'data/simulation_results/iowa_site_diagnostics_20261031/source_calendar_conflicts.csv']]
    paths += [base / 'analysis' / name for name in ['day_predictions.csv.gz', 'day_stages.csv']]
    for folder in sorted((base / 'fits').glob('spatial_*')):
        paths += [folder / name for name in ['memberships.csv.gz', 'stage_schedules.npz', 'bundle.pkl']]
    return {str(path.relative_to(ROOT)): sha(path) for path in paths}

def endpoint_trace(base, out):
    labels = pd.read_csv(dataset_file(base, 'labels.csv.gz'), low_memory=False)
    cols = ['label_id', 'case', 'u', 'protocol', 'common_finite'] + [f'{f}_error_days' for f in FAMILIES]
    parts = []
    for block in pd.read_csv(base / 'analysis/day_predictions.csv.gz', usecols=cols, chunksize=100000):
        part = block[block.protocol.eq('spatial') & block.label_id.isin(labels[labels.stage.eq('R5')].label_id) & block.common_finite]
        if len(part):
            parts.append(part)
    q = pd.concat(parts, ignore_index=True).merge(labels, on=['label_id', 'u'], validate='one_to_one')
    assert len(q) == 417 and q.source.eq('C2D2').all() and q.observation_role.eq('stage_at_visit').all()
    for case, group in q.groupby('case'):
        with np.load(base / 'fits' / case / 'stage_schedules.npz') as z:
            at = pd.Index(z['u']).get_indexer(group.u)
            assert (at >= 0).all()
            for family in FAMILIES:
                schedule = z[family][at].astype(float)
                e = stage_interval_error(schedule, np.full(len(group), 15), group.elapsed_days.to_numpy())
                np.testing.assert_allclose(e, group[f'{family}_error_days'], rtol=0, atol=1e-10)
                for stage in ['R4', 'R5', 'R6']:
                    q.loc[group.index, f'{family}_{stage}_days'] = schedule[:, STAGES.index(stage)]
    summary = []
    for family in FAMILIES:
        e = q[f'{family}_error_days'].to_numpy()
        low = q[f'{family}_R5_days'].to_numpy()
        high = q[f'{family}_R6_days'].to_numpy()
        t = q.elapsed_days.to_numpy()
        negative = e < 0
        positive = e > 0
        inside = e == 0
        np.testing.assert_allclose(e[negative], high[negative] - t[negative], rtol=0, atol=1e-10)
        summary.append(dict(family=family, n=len(q), bias=float(e.mean()), mae=float(abs(e).mean()), negative_count=int(negative.sum()), positive_count=int(positive.sum()), compatible_count=int(inside.sum()), negative_pct=float(100 * negative.mean()), r5_only_mae_lower_bound=float(np.maximum(-e, 0).mean()), max_mae_reduction_from_r5_start_alone=float(np.maximum(e, 0).mean()), negative_mean=float(e[negative].mean()), median_r5_r6_duration=float(np.nanmedian(high - low)), mean_predicted_r6=float(np.nanmean(high)), mean_r5_assessment=float(t.mean())))
    r = pd.DataFrame(summary)
    print(r.to_string(index=False))
    r.to_csv(out / 'r5_endpoint_summary.csv', index=False)
    q.to_csv(out / 'r5_endpoint_records.csv.gz', index=False, compression={'method': 'gzip', 'mtime': 0})
    print('common stage fields', q.statistic.value_counts().to_dict(), q.BBCH_selected.value_counts().to_dict(), 'cells', q.weather_cell.nunique())
    paired = labels[labels.u.isin(q.u) & labels.stage.eq('R6')]
    print('paired R6 rows', len(paired), paired.groupby(['source', 'observation_role']).size().to_dict())
    print('DWD heads', labels[labels.source.eq('DWD')].stage.value_counts().to_dict())
    print('CI', pd.read_csv(base / 'analysis/day_stages.csv').query("stage=='R5' and protocol=='spatial' and metric=='bias_days'")[['family', 'value', 'low', 'high', 'observations', 'locations']].to_string(index=False))
    return (r, q)

def parameter_profile(d, base, out):
    factors = np.array([1.0, 1.025, 1.05, 1.1, 1.2])
    rows = []
    for family, folder in [('T', 'linear_thermal'), ('nonlinear_T', 'beta_thermal')]:
        first = load(ROOT / 'model' / folder / 'weights' / base.name / 'spatial_f0_w0.25/model.json')
        artifact = first.bundle['models'][family]
        progress = _progress(d.raw, d.lengths, artifact['response'], artifact['curvature'])
        progress_tensor = torch.tensor(progress)
        for casepath in sorted((base / 'fits').glob('spatial_*/memberships.csv.gz')):
            case = casepath.parent.name
            mem = pd.read_csv(casepath)
            source_ids = mem.loc[mem.role.isin(['training', 'validation']), 'u'].to_numpy(int)
            target_ids = mem.loc[mem.role.eq('test'), 'u'].to_numpy(int)
            checkpoint = ROOT / 'model' / folder / 'weights' / base.name / case / 'model.json'
            model = load(checkpoint)
            artifact = model.bundle['models'][family]
            with torch.no_grad():
                schedules, valid = _crossings(progress_tensor, torch.tensor(artifact['thresholds']), d.lengths)
            baseline = np.where(valid.numpy(), schedules.numpy(), np.nan)
            with np.load(casepath.parent / 'stage_schedules.npz') as saved:
                np.testing.assert_allclose(baseline[saved['u']], saved[family], rtol=0, atol=0, equal_nan=True)
            shifted = []
            for factor in factors:
                demand = np.float32(artifact['thresholds'][-1] * factor)
                with torch.no_grad():
                    arrival, available = _crossings(progress_tensor, torch.tensor([demand]), d.lengths)
                shifted.append(np.where(available.numpy()[:, 0], arrival.numpy()[:, 0], np.nan))
            shifted = np.stack(shifted)
            np.testing.assert_allclose(shifted[0], baseline[:, -1], rtol=0, atol=0, equal_nan=True)
            with (casepath.parent / 'bundle.pkl').open('rb') as f:
                joint = pickle.load(f)
            link = _load_state(OrderedStageLink(), joint['links'][family]['state'])
            source_dates, source_assess = _admit(d.dates, d.visits, source_ids, d.lengths, d.units)
            dw = _weights(source_dates)
            vw = _weights(source_assess, True)
            r5_mass = float(vw[source_assess._lo.eq(16)].sum())
            for phase, ids in [('calibration', source_ids), ('test', target_ids)]:
                a = d.visits[d.visits.u.isin(ids) & d.visits.stage.eq('R5')].copy()
                dates = d.dates[d.dates.u.isin(ids) & d.dates.stage.eq('R6')].copy()
                common_a = np.isfinite(baseline[a.u, 15]) & np.isfinite(shifted[:, a.u]).all(axis=0)
                common_d = np.isfinite(shifted[:, dates.u]).all(axis=0)
                a = a.loc[common_a]
                dates = dates.loc[common_d]
                for i, factor in enumerate(factors):
                    values = baseline.copy()
                    values[:, 16] = shifted[i]
                    e = stage_interval_error(values[a.u.to_numpy(int)], np.full(len(a), 15), a.elapsed_days.to_numpy(float))
                    ed = values[dates.u.to_numpy(int), 16] - dates.observed.to_numpy(float)
                    all_dates = d.dates[d.dates.u.isin(ids) & d.dates.stage.eq('R6')]
                    all_r5 = d.visits[d.visits.u.isin(ids) & d.visits.stage.eq('R5')]
                    row = dict(family=family, case=case, phase=phase, R6_threshold_multiplier=float(factor), R6_threshold=float(artifact['thresholds'][-1] * factor), R5_n_fixed=len(a), R5_MAE=float(abs(e).mean()), R5_bias=float(e.mean()), R6_date_n_fixed=len(dates), R6_date_MAE=float(abs(ed).mean()), R6_date_bias=float(ed.mean()), R6_date_available=int(np.isfinite(shifted[i, all_dates.u]).sum()), R6_date_total=len(all_dates), R5_end_available=int(np.isfinite(shifted[i, all_r5.u]).sum()), R5_total=len(all_r5), calibration_R5_assessment_weight=r5_mass, joint_assessment_weight=0.25)
                    if phase == 'calibration':
                        p = values[source_dates.u.to_numpy(int), source_dates['head'].to_numpy(int)]
                        ok = np.isfinite(p)
                        date_loss = float(np.dot(dw[ok], abs(p[ok] - source_dates.observed.to_numpy()[ok])) / dw[ok].sum() / 10)
                        with torch.no_grad():
                            probs = link(torch.tensor(values[source_assess.u.to_numpy(int)], dtype=torch.float32), torch.tensor(source_assess.visit_das.to_numpy(), dtype=torch.float32), torch.tensor(source_assess._stat.to_numpy()))
                            nll = range_nll(probs, source_assess._lo.to_numpy(), source_assess._hi.to_numpy()).numpy()
                        row.update(source_frozen_link_joint_score=date_loss + 0.25 * float(np.dot(vw, nll)), source_invalid_dates=int((~ok).sum()), saved_link_scale_days=float(link.log_day_scale.exp().clamp(0.5, 15).detach()))
                    rows.append(row)
            print(family, case, 'done', flush=True)
    r = pd.DataFrame(rows)
    r.to_csv(out / 'r5_parameter_profile.csv', index=False)
    for (family, phase), q in r.groupby(['family', 'phase']):
        print(family, phase)
        print(q.groupby('R6_threshold_multiplier')[['R5_MAE', 'R5_bias', 'R6_date_MAE', 'R6_date_bias', 'R6_date_available', 'R6_date_total', 'source_frozen_link_joint_score', 'source_invalid_dates']].mean().round(4).to_string())
    return r

def run(base=BASE, out=None):
    base = release_directory(base)
    if base != BASE:
        raise ValueError('The diagnostic requires the frozen current paper cohort')
    out = Path(out) if out is not None else base / 'analysis'
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    summary, records = endpoint_trace(base, out)
    data = load_dataset(base)
    profile = parameter_profile(data, base, out)
    pooled = []
    for (family, phase, factor), part in profile.groupby(['family', 'phase', 'R6_threshold_multiplier']):
        item = dict(family=family, phase=phase, R6_threshold_multiplier=float(factor))
        for stage, n in [('R5', 'R5_n_fixed'), ('R6_date', 'R6_date_n_fixed')]:
            item[n] = int(part[n].sum())
            for metric in ['MAE', 'bias']:
                item[stage + '_' + metric] = float(np.average(part[stage + '_' + metric], weights=part[n]))
        for key in ['R6_date_available', 'R6_date_total', 'R5_end_available', 'R5_total']:
            item[key] = int(part[key].sum())
        pooled.append(item)
    pd.DataFrame(pooled).to_csv(out / 'r5_parameter_profile_pooled.csv', index=False)
    labels = data.labels
    all_r5 = labels[labels.stage.eq('R5')]
    conflicts = pd.read_csv(ROOT / 'data/simulation_results/iowa_site_diagnostics_20261031/source_calendar_conflicts.csv')
    proof = dict(complete=True, observations=len(records), locations=records.weather_cell.nunique(), all_qualified_R5_records=len(all_r5), all_R5_records_are_assessments=bool(all_r5.observation_role.eq('stage_at_visit').all()), no_dated_R5_arrivals=not labels[labels.observation_role.eq('stage_onset_date')].stage.eq('R5').any(), source_statistics=records.statistic.value_counts().to_dict(), source_codes=records.BBCH_selected.value_counts().to_dict(), known_sowing_calendar_conflicts_in_R5=int(records.label_id.isin(conflicts.label_id).sum()), saved_error_replay='All five families agree with saved spatial R5 errors to 1e-10 d', endpoint_identity='Every negative R5 error equals predicted R6 minus the assessment day', fixed_R6_MAE_lower_bound='Mean negative absolute error contribution; R5 start changes cannot remove it', profile_multipliers=[1.0, 1.025, 1.05, 1.1, 1.2], profile_support='For each model and fold, identical finite R5 and dated R6 observations across all multipliers; full endpoint availability reported separately', source_score='Weighted dated MAE / 10 + 0.25 times category-balanced assessment NLL, with the final saved reporting scale held fixed; not a joint-reoptimization profile', source_category_weight_R5=profile[profile.phase.eq('calibration')].calibration_R5_assessment_weight.tolist(), source_selection='No candidate selected from outer test outcomes; checkpoints are unchanged', inputs={str(dataset_file(base, 'labels.csv.gz').relative_to(ROOT)): sha(dataset_file(base, 'labels.csv.gz')), str((base / 'analysis/day_predictions.csv.gz').relative_to(ROOT)): sha(base / 'analysis/day_predictions.csv.gz')}, models={str(checkpoint_path(f, case).relative_to(ROOT)): sha(checkpoint_path(f, case)) for f in ['T', 'nonlinear_T'] for case in profile.case.unique()}, files={name: sha(out / name) for name in ['r5_endpoint_summary.csv', 'r5_endpoint_records.csv.gz', 'r5_parameter_profile.csv', 'r5_parameter_profile_pooled.csv']})
    proof['inputs'] = evidence_inputs(base)
    proof['units'] = 'All errors, durations and arrival offsets are in d'
    proof['source_selection'] = 'All five multipliers are descriptive perturbations; original calibrated checkpoints are unchanged'
    (out / 'r5_diagnostic_verification.json').write_text(json.dumps(proof, indent=2) + '\n')
    return proof
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    print(json.dumps(run(out=args.output), indent=2))
