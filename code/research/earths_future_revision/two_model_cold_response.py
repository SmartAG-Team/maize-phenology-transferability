"""Replay saved models under small temperature pulses; no accuracy claims."""
from __future__ import annotations
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from model.common.features import _event
from model.common.schema import STAGES
from model.common.state import _load_state
from model.mlp.model import _mlp
from model.prediction import _predict_artifact
from simulation.common.data import BASE, ROOT, load_dataset
from research.earths_future_revision.two_model_config import TRIAL
from research.earths_future_revision.two_model_statistics import _cluster_means
from .two_model_cold_diagnostics import bounds, sha, OUT, SEED, sources as analysis_sources

GROUPS = dict(baseline_dates=slice(5, 8), prefix_weather=slice(25, 33),
              recent7_weather=slice(33, 41), recent30_weather=slice(41, 49),
              thermal_accumulation=slice(49, 50))
RESPONSE_GROUPS = dict(
    baseline_dates=list(range(5, 8)),
    temperature_summaries=[25,26,28,29,30,32,33,34,36,37,38,40,41,42,44,45,46,48],
    daylength_summaries=[27,31,35,39,43,47],
    thermal_accumulation=[49])


def integrated_change(model, start, end, nodes=32):
    """Gauss-Legendre integrated gradients between two generated feature vectors."""
    z0, dz = np.asarray(start, np.float32), np.asarray(end - start, np.float32)
    positions, weights = np.polynomial.legendre.leggauss(nodes)
    integral = np.zeros_like(z0, dtype=np.float64)
    for position, weight in zip((positions + 1) / 2, weights / 2):
        z = torch.tensor(z0 + position * dz, dtype=torch.float32, requires_grad=True)
        value = model(z).sum()
        gradient = torch.autograd.grad(value, z)[0].detach().numpy()
        integral += weight * gradient
    attribution = integral * dz
    with torch.no_grad():
        change = (model(torch.tensor(np.asarray(end, np.float32))) -
                  model(torch.tensor(np.asarray(start, np.float32)))).squeeze(-1).numpy()
    error = attribution.sum(axis=1) - change
    if nodes == 32 and np.any(abs(error) > .005):
        retry = abs(error) > .005
        attribution[retry], error[retry] = integrated_change(model, start[retry], end[retry], nodes=128)
    return attribution, error


def verify_integrated_change():
    # A linear model has an exact, independently known attribution.
    network = torch.nn.Linear(3, 1)
    with torch.no_grad():
        network.weight.copy_(torch.tensor([[2., -3., 1.]]))
        network.bias.fill_(7.)
    start, end = np.array([[0., 1., 2.]], np.float32), np.array([[3., 2., 1.]], np.float32)
    values, error = integrated_change(network, start, end)
    np.testing.assert_allclose(values, [[6., -3., -1.]], atol=1e-6)
    np.testing.assert_allclose(error, 0., atol=1e-6)


def run():
    torch.set_num_threads(1)
    verify_integrated_change()
    initial_sources = analysis_sources() + [Path(__file__), OUT / 'phase_records.csv.gz']
    before = {str(p.relative_to(ROOT)):sha(p) for p in initial_sources}
    data = load_dataset()
    phases = pd.read_csv(OUT / 'phase_records.csv.gz')
    phases = phases[phases.phase.isin(['sowing_emergence', 'milk_maturity'])].copy()
    phases = phases[np.isfinite(phases[['linear', 'residual']]).all(axis=1)]
    sources = list(initial_sources)
    records, attributions, receipts = [], [], []
    rng = np.random.default_rng(SEED)
    for case_name, case_rows in phases.groupby('case', sort=True):
        new = TRIAL / 'fits' / case_name
        proof = json.loads((new/'complete.json').read_text())
        assert sha(new/'bundle.pkl') == proof['files']['bundle.pkl']
        sources += [new/name for name in ('bundle.pkl','complete.json','stage_schedules.npz')]
        with (new/'bundle.pkl').open('rb') as f:
            residual_artifact = pickle.load(f)['model']
        assert residual_artifact['base']['response'] == 'linear'
        artifacts = dict(linear=residual_artifact['base'], residual=residual_artifact)
        assert len(residual_artifact['mean']) == 50
        network = _load_state(_mlp(50), residual_artifact['state']).eval()
        for parameter in network.parameters():
            parameter.requires_grad_(False)
        for phase, candidates in case_rows.groupby('phase', sort=True):
            candidates = candidates.copy()
            candidates['sample_stratum'] = np.select([candidates.temperature < 10, candidates.temperature < 15], [0, 1], default=2)
            sampled = []
            for stratum, q in candidates.groupby('sample_stratum', sort=True):
                count = min(200, len(q))
                selected = q.iloc[np.sort(rng.choice(len(q), count, replace=False))].copy()
                selected['sampling_weight'] = len(q) / count
                sampled.append(selected)
            q = pd.concat(sampled, ignore_index=True)
            global_ids, ids = q.u.to_numpy(int), np.arange(len(q))
            raw = np.asarray(data.raw[global_ids]).copy()
            lengths, context = data.lengths[global_ids], data.context[global_ids]
            units = data.units.iloc[global_ids].reset_index(drop=True)
            baseline = {name:_predict_artifact(artifact, raw, lengths, context, units, ids)
                        for name,artifact in artifacts.items()}
            hi = STAGES.index('VE' if phase == 'sowing_emergence' else 'R6')
            lo = None if phase == 'sowing_emergence' else STAGES.index('R3')
            def duration(schedule):
                return schedule[:, hi] - (0 if lo is None else schedule[:, lo])
            replay = []
            for name in artifacts:
                error = float(np.nanmax(abs(duration(baseline[name]) - q[name].to_numpy())))
                np.testing.assert_allclose(duration(baseline[name]), q[name], atol=2e-4, rtol=0)
                replay.append(error)
            f0 = _event(raw, lengths, context, ids, baseline['linear'], 'linear', 1.)
            day = np.arange(raw.shape[1])[None, :]
            start = np.zeros(len(q)) if lo is None else q.observed_end.to_numpy() - 30
            end = np.full(len(q), 30.) if lo is None else q.observed_end.to_numpy()
            assert (start >= 0).all() and (end <= raw.shape[1]).all()
            pulse = (day >= start[:, None]) & (day < end[:, None])
            for amplitude in (1., 2.):
                warmed = raw.copy()
                warmed[:, :, :2] += (amplitude * pulse[:, :, None]).astype(np.float32)
                shifted = {name:_predict_artifact(artifact, warmed, lengths, context, units, ids)
                           for name,artifact in artifacts.items()}
                result = q[['u', 'location_id', 'weather_cell', 'protocol', 'phase', 'case',
                            'temperature', 'sample_stratum', 'sampling_weight']].copy()
                result['warming_c'] = amplitude
                result['pulse_start'], result['pulse_end'] = start, end
                result['pulse_overlaps_supraoptimal_mean_temperature'] = (
                    pulse & (raw[:, :, :2].mean(axis=2) + amplitude > 30)).any(axis=1)
                for name in artifacts:
                    result[name + '_duration_change_d'] = duration(shifted[name]) - duration(baseline[name])
                    result[name + '_end_change_d'] = shifted[name][:, hi] - baseline[name][:, hi]
                    result[name + '_start_change_d'] = 0. if lo is None else shifted[name][:, lo] - baseline[name][:, lo]
                result['ml_minus_linear_sensitivity_d'] = (
                    result.residual_duration_change_d - result.linear_duration_change_d)
                records.append(result)
                if amplitude != 2.:
                    continue
                f1 = _event(warmed, lengths, context, ids, shifted['linear'], 'linear', 1.)
                total = np.zeros((len(q), 50))
                completeness = np.zeros(len(q))
                for head, sign in [(hi, 1), *([] if lo is None else [(lo, -1)])]:
                    z0 = (f0[:, head] - residual_artifact['mean']) / residual_artifact['scale']
                    z1 = (f1[:, head] - residual_artifact['mean']) / residual_artifact['scale']
                    assert np.isfinite(z0).all() and np.isfinite(z1).all()
                    values, error = integrated_change(network, z0, z1)
                    total += sign * values
                    completeness += sign * error
                assert np.max(abs(completeness)) < .02
                attribution = q[['u','location_id','weather_cell','protocol','phase','case',
                                 'temperature','sample_stratum','sampling_weight']].copy()
                for name, columns in GROUPS.items():
                    attribution[name] = total[:, columns].sum(axis=1)
                for name, columns in RESPONSE_GROUPS.items():
                    attribution['path_' + name] = total[:, columns].sum(axis=1)
                for j in range(50):
                    attribution[f'feature_{j:02d}'] = total[:,j]
                attribution['unchanged_context_and_stage'] = total[:, np.r_[0:5, 8:25]].sum(axis=1)
                assert np.max(abs(attribution.unchanged_context_and_stage)) < 1e-8
                # The projection term includes the ordering/clamping operation and
                # numerical quadrature residual; its latter contribution is checked.
                attribution['ordering_projection'] = result.ml_minus_linear_sensitivity_d - total.sum(axis=1)
                attribution['total_sensitivity_change_d'] = result.ml_minus_linear_sensitivity_d
                attribution['quadrature_completeness_error_d'] = completeness
                attributions.append(attribution)
            receipts.append(dict(case=case_name, phase=phase, sampled=len(q), eligible=len(candidates),
                                 maximum_schedule_replay_error_d=max(replay)))
            print('REPLAYED', case_name, phase, len(q), flush=True)
    records, attributions = pd.concat(records, ignore_index=True), pd.concat(attributions, ignore_index=True)
    records.to_csv(OUT / 'temperature_pulse_records.csv.gz', index=False)
    attributions.to_csv(OUT / 'temperature_pulse_attributions.csv.gz', index=False)
    summary, attribution_summary = [], []
    for (protocol, phase, amplitude), q in records.groupby(['protocol','phase','warming_c']):
        for group, mask in [('all', np.ones(len(q), bool)), ('below10C', q.temperature < 10),
                            ('below15C', q.temperature < 15), ('atleast15C', q.temperature >= 15)]:
            b = q.loc[mask]
            if not len(b):
                continue
            columns = [name + '_duration_change_d' for name in ('linear','residual')]
            columns += ['ml_minus_linear_sensitivity_d']
            b = b[np.isfinite(b[columns]).all(axis=1)]
            point, draws, cells = _cluster_means(b, b[columns], replicates=4000, seed=SEED,
                                               weights=b.sampling_weight)
            for j,column in enumerate(columns):
                low, high = bounds(draws[:,j])
                summary.append(dict(protocol=protocol,phase=phase,warming_c=amplitude,group=group,
                    metric=column,value=point[j],low=low,high=high,sampled_sequences=len(b),
                    represented_sequences=b.sampling_weight.sum(),weather_cells=cells))
    for (protocol, phase), q in attributions.groupby(['protocol','phase']):
        for group, mask in [('all', np.ones(len(q), bool)), ('below10C', q.temperature < 10),
                            ('below15C', q.temperature < 15), ('atleast15C', q.temperature >= 15)]:
            b = q.loc[mask]
            if not len(b):
                continue
            columns = [*GROUPS, 'ordering_projection', 'total_sensitivity_change_d']
            point, draws, cells = _cluster_means(b,b[columns],replicates=4000,seed=SEED,weights=b.sampling_weight)
            np.testing.assert_allclose(point[:-1].sum(),point[-1],atol=1e-8,rtol=0)
            for j,column in enumerate(columns):
                low, high = bounds(draws[:,j])
                attribution_summary.append(dict(protocol=protocol,phase=phase,group=group,component=column,
                    value=point[j],low=low,high=high,sampled_sequences=len(b),weather_cells=cells))
    pd.DataFrame(summary).to_csv(OUT / 'temperature_pulse_summary.csv', index=False)
    pd.DataFrame(attribution_summary).to_csv(OUT / 'temperature_pulse_attribution_summary.csv', index=False)
    response_summary = []
    for (protocol, phase), q in attributions.groupby(['protocol','phase']):
        for group, mask in [('all',np.ones(len(q),bool)),('below10C',q.temperature<10),
                            ('below15C',q.temperature<15),('atleast15C',q.temperature>=15)]:
            b = q.loc[mask]
            if not len(b):
                continue
            columns = ['path_' + name for name in RESPONSE_GROUPS]
            columns += ['ordering_projection', 'total_sensitivity_change_d']
            point, draws, cells = _cluster_means(b,b[columns],replicates=4000,seed=SEED,weights=b.sampling_weight)
            np.testing.assert_allclose(point[:-1].sum(),point[-1],atol=1e-8,rtol=0)
            for j,column in enumerate(columns):
                low, high = bounds(draws[:,j])
                response_summary.append(dict(protocol=protocol,phase=phase,group=group,
                    component=column.removeprefix('path_'),value=point[j],low=low,high=high,
                    sampled_sequences=len(b),weather_cells=cells))
    pd.DataFrame(response_summary).to_csv(OUT/'temperature_pulse_feature_groups.csv',index=False)
    pd.DataFrame(receipts).to_csv(OUT / 'temperature_pulse_replay_checks.csv', index=False)
    # Endpoint decomposition on the complete observed, two-model phase cohort.
    decomposition = []
    for (protocol, phase), q in phases.groupby(['protocol','phase']):
        for group, mask in [('all',np.ones(len(q),bool)),('below15C',q.temperature<15),('atleast15C',q.temperature>=15)]:
            b = q.loc[mask]
            values = np.column_stack([b.residual_start-b.linear_start,b.residual_end-b.linear_end,
                                      b.residual-b.linear])
            np.testing.assert_allclose(values[:,1]-values[:,0],values[:,2],atol=1e-10,rtol=0)
            point, draws, cells = _cluster_means(b,values,replicates=4000,seed=SEED)
            for j,component in enumerate(('start_date_correction','end_date_correction','local_duration_correction')):
                low, high = bounds(draws[:,j])
                decomposition.append(dict(protocol=protocol,phase=phase,group=group,component=component,
                    value=point[j],low=low,high=high,records=len(b),weather_cells=cells))
    pd.DataFrame(decomposition).to_csv(OUT / 'phase_endpoint_decomposition.csv',index=False)
    assert all(sha(ROOT/path)==digest for path,digest in before.items())
    proof = dict(complete=True,published_families=['T','linear_MLP'],new_fitting=False,
        self_check_passed=True,source_sha256={str(p.relative_to(ROOT)):sha(p) for p in sources},
        output_sha256={p.name:sha(p) for p in
            [*sorted(OUT.glob('temperature_pulse*.csv*')), OUT/'phase_endpoint_decomposition.csv']},
        warming='Add1 or2C to both Tmin/Tmax over first30days or the30days before observed maturity',
        sampling='Up to200 sequences per case, phase and <10/10-15/>=15C stratum; inverse-selection weights',
        inference='Model-response experiment only; original observed outcomes are never used as warmed accuracy targets',
        attribution='Integrated gradients of the raw neural correction along the generated feature-change path; ordering residual retained separately',
        maximum_quadrature_error_d=float(abs(attributions.quadrature_completeness_error_d).max()))
    (OUT/'counterfactual_verification.json').write_text(json.dumps(proof,indent=2)+'\n')
    print('COUNTERFACTUAL_COMPLETE',flush=True)



