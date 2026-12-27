"""simulation calibration implementation."""
from __future__ import annotations

import numpy as np
import torch
import time
from model.common.reference import BETA_CURVATURE_GRID, BETA_SOURCE_DOI
from model.common.schema import FAMILIES, N_STAGES, STAGES, VERSION
from model.common.checkpoints import FORMAT as CHECKPOINT_FORMAT
from model.common.state import _device
from model.prediction import predict_bundle
from simulation.beta_thermal.calibration import _select_beta
from simulation.common.normalization import source_normalizer
from simulation.common.observations import _admit, _effective_ids
from simulation.common.reporting import _fit_reporting
from simulation.common.residual import _residual_fit
from simulation.common.selection import _extended_selection
from simulation.common.teachers import _teacher_curvatures, _teachers
from simulation.common.thermal import _thermal_fit
from simulation.transformer.calibration import _neural_fit


def fit_bundle(raw, lengths, context, units, dates, visits, train_units, tune_units, *, joint_weight=.25, seed=17, steps=320, family=None):
    """Select on source blocks, then refit all eligible source observations.

    ``lengths`` specifies permitted FITTING weather prefixes. Pass full inference
    lengths separately to ``predict_bundle``. Initial candidates are 0/80/160/320
    truncated at ``steps``. MLP/Transformer maximum-budget winners with continuing
    source-validation improvement receive doubled budgets through 2560 updates.
    All source rows retain positive hierarchical weight; no fixed site budget is
    imposed. Artifacts contain arrays/states/forests only.
    """
    active = FAMILIES if family is None else (family,)
    if any(name not in FAMILIES for name in active):
        raise ValueError('Unsupported calibration family')
    start = time.monotonic()
    torch.set_num_threads(2)
    raw, lengths, context = np.asarray(raw, np.float32), np.asarray(lengths, int), np.asarray(context, np.float32)
    if raw.ndim != 3 or raw.shape[2] != 3 or len(units) != len(raw) or lengths.shape != (len(raw),):
        raise ValueError('Aligned raw[N,H,3], lengths and units required')
    if context.ndim != 2 or len(context) != len(raw) or context.shape[1] < 2:
        raise ValueError('At least two aligned source-known climate context columns required')
    if steps < 0 or joint_weight < 0 or not np.isfinite(joint_weight):
        raise ValueError('Nonnegative optimization budget and finite source weight required')
    if not np.array_equal(units.u.to_numpy(), np.arange(len(raw))):
        raise ValueError('Units must follow contiguous weather-array u order')
    if (lengths < 0).any() or (lengths > raw.shape[1]).any():
        raise ValueError('Valid fitting weather prefix lengths required')
    train_ids, tune_ids = np.unique(np.asarray(train_units, int)), np.unique(np.asarray(tune_units, int))
    if set(train_ids) & set(tune_ids):
        raise ValueError('Source fitting and tuning units overlap')
    indexed = units.set_index('u')
    for name in ['block']:
        if set(indexed.loc[train_ids, name]) & set(indexed.loc[tune_ids, name]):
            raise ValueError(f'Source fitting/tuning {name} overlap')
    td, tv = _admit(dates, visits, train_ids, lengths, units)
    vd, vv = _admit(dates, visits, tune_ids, lengths, units)
    sd, sv = _admit(dates, visits, np.union1d(train_ids, tune_ids), lengths, units)
    if not len(td) and (joint_weight == 0 or not len(tv)):
        raise ValueError('No usable fitting observations under the declared source weight')
    effective = _effective_ids(sd, sv, joint_weight)
    cache = dict(raw=raw, lengths=lengths, context=context, units=units, progress={})
    models, selections, links = {}, {}, {}
    tune = (vd, vv) if len(vd) or (joint_weight > 0 and len(vv)) else None
    if set(active) & {'T', 'thermal_transformer'}:
        selected_t, _, selected_steps, history = _thermal_fit(cache, td, tv, 'linear', 1., joint_weight, steps, seed, tune)
        final_t, _, _, _ = _thermal_fit(cache, sd, sv, 'linear', 1., joint_weight, selected_steps, seed, fixed=True)
        models['T'] = final_t
        selections['T'] = dict(selected_steps=selected_steps, candidates=history)
        print(f'joint_fit T complete; updates={selected_steps}', flush=True)
    beta_curvature = None
    if set(active) & {'nonlinear_T', 'residual_RF', 'residual_MLP'}:
        selected_nonlinear, _, nonlinear_steps, trials = _select_beta(cache, td, tv,
            joint_weight, steps, seed, tune)
        models['nonlinear_T'], _, _, _ = _thermal_fit(cache, sd, sv, 'beta', selected_nonlinear['curvature'],
            joint_weight, nonlinear_steps, seed, fixed=True)
        models['nonlinear_T']['baseline_family'] = 'nonlinear_T'
        beta_curvature = float(models['nonlinear_T']['curvature'])
        selections['nonlinear_T'] = dict(response='beta', curvature=selected_nonlinear['curvature'], selected_steps=nonlinear_steps, candidates=trials)
        print(f"joint_fit nonlinear_T complete; beta_curvature={selected_nonlinear['curvature']}; updates={nonlinear_steps}", flush=True)
    train_receipts, final_receipts = [], []
    if set(active) & {'residual_RF', 'residual_MLP'}:
        teacher_train, train_receipts = _teachers(cache, td, tv, joint_weight, steps, seed + 100)
        teacher_final, final_receipts = _teachers(cache, sd, sv, joint_weight, steps, seed + 200)
        train_curvature = _teacher_curvatures(len(raw), train_receipts)
        final_curvature = _teacher_curvatures(len(raw), final_receipts)
    for family, kind in [('residual_RF', 'RF'), ('residual_MLP', 'MLP')]:
        if family not in active:
            continue
        runner = lambda budget: _residual_fit(kind, cache, td, tv, joint_weight, teacher_train,
            selected_nonlinear, budget, seed, tune, teacher_curvature=train_curvature)
        if kind == 'MLP':
            selected, extensions, maximum_budget = _extended_selection(runner, steps, family)
        else:
            selected, extensions, maximum_budget = runner(steps), [], steps
        _, _, chosen_steps, history = selected
        model, _, _, _ = _residual_fit(kind, cache, sd, sv, joint_weight, teacher_final,
            models['nonlinear_T'], chosen_steps, seed, fixed=True, teacher_curvature=final_curvature)
        models[family] = model
        selections[family] = dict(selected_steps=chosen_steps, candidates=history,
            baseline_family='nonlinear_T', baseline_response='beta', baseline_curvature=float(models['nonlinear_T']['curvature']),
            initial_budget=int(steps), final_selection_budget=int(maximum_budget),
            budget_extensions=extensions, maximum_budget_reached=bool(chosen_steps >= 2560))
        print(f'joint_fit {family} complete; updates={chosen_steps}', flush=True)
    if 'thermal_transformer' in active:
        selected, extensions, maximum_budget = _extended_selection(
            lambda budget: _neural_fit(cache, td, tv, joint_weight, selected_t, budget, seed, tune),
            steps, 'thermal_transformer')
        _, _, chosen_steps, history = selected
        models['thermal_transformer'], _, _, _ = _neural_fit(cache, sd, sv, joint_weight, final_t, chosen_steps, seed, fixed=True)
        selections['thermal_transformer'] = dict(selected_steps=chosen_steps, candidates=history,
            initial_budget=int(steps), final_selection_budget=int(maximum_budget),
            budget_extensions=extensions, maximum_budget_reached=bool(chosen_steps >= 2560))
        print(f'joint_fit thermal_transformer complete; updates={chosen_steps}', flush=True)
    bundle = dict(version=VERSION, families=list(active), models={f: models[f] for f in active}, links=links)
    if len(active) == 1:
        bundle.update(checkpoint_format=CHECKPOINT_FORMAT, stage_order=list(STAGES))
    source_ids = np.unique(np.r_[sd.u.to_numpy(int), sv.u.to_numpy(int)])
    prediction = predict_bundle(bundle, raw, lengths, context, units, source_ids)
    for family in active:
        schedule = np.full((len(raw), N_STAGES), np.nan)
        schedule[source_ids] = prediction[family]
        links[family] = _fit_reporting(schedule, sv, steps, seed)
    norm = source_normalizer(raw, lengths, effective)
    bundle['normalization'] = norm
    bundle['receipts'] = dict(joint_weight=float(joint_weight), seed=int(seed), max_updates=int(steps),
        final_source_units=effective.tolist(), normalization_units=norm['source_units'],
        stage_order=list(STAGES), process_reference='Linear OpenCropModel maize reference; Yin et al. (1995) Eq.8b beta response with fixed 8/30/44 C cardinals and 22 equivalent-degree-day peak', beta_source_doi=BETA_SOURCE_DOI, beta_curvature_grid=list(BETA_CURVATURE_GRID), threshold_estimation='All seventeen positive ordered thresholds jointly optimized under mixed loss; hierarchical weighted DWD medians initialize only', source_date_rows=len(sd), source_visit_rows=len(sv), fitting_date_rows=len(td), tuning_date_rows=len(vd),
        fitting_visit_rows=len(tv), tuning_visit_rows=len(vv), source_exact_head_counts=sd['head'].value_counts().sort_index().to_dict(),
        source_visit_categories=sv._lo.value_counts().sort_index().to_dict(),
        selected=selections, teacher_memberships=dict(inner=train_receipts, final=final_receipts),
        thermal_checkpoint_policy='Positive budgets select only positive update checkpoints; step zero is diagnostic only; explicit zero-budget smoke fits are permitted',
        residual_baseline_family='nonlinear_T' if beta_curvature is not None else None,
        residual_baseline_response='beta' if beta_curvature is not None else None, residual_baseline_curvature=beta_curvature,
        teacher_selection='Three excluded-group folds; own remaining-group 20% validation selects beta curvature and updates, followed by refit excluding held groups; declared budget never selected using held responses',
        RF_target_type='negative_gradient_of_mixed_observation_loss',
        RF_algorithm='functional-gradient random-forest updates, squared-error fitting to loss gradients',
        neural_budget_extension='Double a source-validation maximum-budget winner through 640/1280/2560 when availability improves or loss improves >0.001 at unchanged availability; budgets <80 never extend',
        created_exact_dates_from_visits=0, observed_phase_input=False,
        selection='source-only lexicographic invalid fraction, then date MAE/10 + weight*visit NLL; earliest tie',
        reporting_links='One source-fitted arrival-time uncertainty scale; no statistic-dependent timing offsets',
        exact_loss='hierarchical seventeen-head date MAE /10', visit_loss='negative log probability mass in observed category interval',
        visit_weighting='Equal development categories, locations and years; uncertain ranges distribute total membership one fractionally across covered categories',
        weighting_version='fractional_categories_1',
        weather_prefix_policy='Only provided fitting lengths; full inference lengths supplied separately',
        timings_seconds=float(time.monotonic() - start), device=_device())
    print(f'joint_fit {len(active)} model(s) and reporting links complete; seconds={time.monotonic() - start:.1f}', flush=True)
    return bundle
from simulation.common.thermal import _Thermal
from simulation.common.observations import _admit
from simulation.common.observations import _attach
from simulation.common.selection import _candidates
from simulation.common.observations import _effective_ids
from simulation.common.selection import _extended_selection
from simulation.common.reporting import _fit_reporting
from simulation.common.objectives import _full_loss
from simulation.common.thermal import _initial
from simulation.common.objectives import _link_probability
from simulation.transformer.calibration import _neural_fit
from simulation.common.residual import _residual_data
from simulation.common.residual import _residual_fit
from simulation.beta_thermal.calibration import _select_beta
from simulation.common.selection import _selection
from simulation.common.teachers import _teacher_curvatures
from simulation.common.teachers import _teachers
from simulation.common.thermal import _thermal_fit
from simulation.common.observations import _weights
from simulation.common.objectives import range_nll
from simulation.common.selection import should_extend_budget
from simulation.common.normalization import source_normalizer
from model.prediction import predict_bundle, stage_probabilities, _predict_artifact
from model.common.state import _device
from model.common.observation import OrderedStageLink, category_bounds, _statistics
from model.common.schedules import _progress, _crossings
from model.common.state import _state, _load_state
from model.mlp.model import _mlp
from model.transformer.model import ThermalTransformer
from model.common.features import event_features, weekly_features
from model.common.reference import OCM_TEMPLATE
DEFAULT_DEMANDS = OCM_TEMPLATE.copy()
from model.common.observation import OrderedStageLink, category_bounds, _statistics
from model.common.schedules import _progress, _crossings
from model.common.state import _state, _load_state
from model.mlp.model import _mlp
from model.transformer.model import ThermalTransformer
from model.common.features import event_features, weekly_features
from model.common.reference import OCM_TEMPLATE
DEFAULT_DEMANDS = OCM_TEMPLATE.copy()
