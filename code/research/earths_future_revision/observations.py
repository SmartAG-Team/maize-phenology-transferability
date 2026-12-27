"""Native-event and observation-operator sensitivity of fixed test predictions.

The conservative subset uses documented morphology anchors in the archived
crosswalk. It does not establish identical population thresholds or exact Iowa
event timing. DWD event dates retain their native provider definitions. No
parameters, source observations or primary fitted predictions are modified.
"""

from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd

from data_paths import dataset_file
from model.common.schema import FAMILIES, STAGES
from research.iowa_beta_qc.data import BASE, ROOT, sha
from research.iowa_beta_qc.day_metrics import clustered_estimates
from research.iowa_beta_qc.insight_mechanisms import interval_effects
from simulation.common.metrics import stage_interval_error
from simulation.common.weather_store import open_native_inputs


DESTINATION = ROOT / 'data/simulation_results/earths_future_revision_20261101/observations'
PROTOCOLS = ('spatial', 'temporal_2011')
ERRORS = [family + '_error_days' for family in FAMILIES]
ANCHOR_BASES = frozenset(['emergence_anchor', 'tassel_morphology_anchor',
    'blister_morphology_anchor', 'milk_morphology_anchor', 'physiological_maturity_anchor'])
DWD_TARGETS = {
    10: 'DWD emergence at approximately 1 cm plant height',
    31: 'DWD first detectable aboveground node',
    53: 'DWD tassel-tip visibility',
    61: 'DWD male-flowering onset',
    75: 'DWD milk stage',
    83: 'DWD early-dough stage',
    87: 'DWD maturity with basal kernel black point',
}


def annotate_targets(labels, crosswalk):
    """Attach native-code criteria without promoting proxies to exact events."""
    required = ['label_id', 'source', 'stage', 'Iowa_raw', 'BBCH_selected',
                'monotonic_adjusted', 'observation_role']
    if set(required) - set(labels):
        raise ValueError('Native target provenance is incomplete')
    if not labels.label_id.is_unique:
        raise ValueError('Repeated source label identity')
    if not labels.source.isin(['DWD', 'C2D2']).all():
        raise ValueError('Unknown observation source')
    if not labels.monotonic_adjusted.isin([True, False]).all():
        raise ValueError('Chronology flags must be Boolean')
    roles = np.where(labels.source.eq('DWD'), 'stage_onset_date', 'stage_at_visit')
    if not np.array_equal(labels.observation_role.to_numpy(), roles):
        raise ValueError('Source and observation operator differ')
    fields = ['BBCH', 'label', 'maize_standard_code', 'conversion_basis',
              'conversion_confidence', 'source_criterion']
    if crosswalk.BBCH.duplicated().any():
        raise ValueError('Repeated native code in crosswalk')
    x = labels.merge(crosswalk[fields], left_on='BBCH_selected', right_on='BBCH',
                     how='left', validate='many_to_one', indicator=True, sort=False)
    if not x._merge.eq('both').all():
        raise ValueError('Native code absent from archived crosswalk')
    if not x.Iowa_raw.eq(x.label).all():
        raise ValueError('Initial model label differs from native-code crosswalk')
    x['chronology_unchanged'] = ~x.monotonic_adjusted & x.stage.eq(x.Iowa_raw)
    x['native_code'] = x.BBCH_selected
    x['standard_native_code'] = x.maize_standard_code.astype(bool)
    x['morphology_anchor'] = x.conversion_basis.isin(ANCHOR_BASES) & x.standard_native_code
    x['exact_iowa_equivalence'] = False
    x['native_target'] = 'BBCH ' + x.native_code.map(lambda v: f'{v:g}') + ' assessment'
    dwd = x.source.eq('DWD')
    native = x.loc[dwd, 'native_code'].map(DWD_TARGETS)
    if native.isna().any():
        raise ValueError('Unknown native DWD criterion')
    x.loc[dwd, 'native_target'] = native
    x['operator'] = np.where(dwd, 'native_event_date_error', 'stage_interval_compatibility')
    return x.drop(columns=['_merge', 'BBCH', 'label'])


def join_predictions(predictions, targets):
    """Validate observation identity before attaching classification metadata."""
    if predictions.duplicated(['protocol', 'label_id']).any() or not targets.label_id.is_unique:
        raise ValueError('Repeated protocol/label identity')
    identities = ['source', 'u', 'unit', 'weather_cell', 'stage_index', 'stage', 'elapsed_days']
    classification = ['BBCH_selected', 'Iowa_raw', 'monotonic_adjusted', 'chronology_unchanged',
        'native_code', 'native_target', 'standard_native_code', 'morphology_anchor',
        'exact_iowa_equivalence', 'conversion_basis', 'conversion_confidence', 'operator']
    merged = predictions.merge(targets[['label_id', *identities, *classification]],
        on='label_id', how='left', validate='many_to_one', suffixes=('', '_target'),
        indicator=True, sort=False)
    if not merged._merge.eq('both').all():
        raise ValueError('Prediction absent from source labels')
    for column in identities:
        if not merged[column].eq(merged[column + '_target']).all():
            raise ValueError('Prediction and native label differ: ' + column)
    merged['five_model_common_finite'] = np.isfinite(merged[ERRORS].to_numpy(float)).all(axis=1)
    return merged.drop(columns=['_merge', *[c + '_target' for c in identities]])


def cohort_masks(frame):
    """Prespecified observation subsets; filters are independent of model errors."""
    native = frame.chronology_unchanged
    standard = frame.standard_native_code & native
    anchor = frame.morphology_anchor & native
    dwd, visit = frame.source.eq('DWD'), frame.source.eq('C2D2')
    return {
        'pooled': np.ones(len(frame), bool),
        'native_dated_events': (dwd & native).to_numpy(),
        'assessment_compatibility': visit.to_numpy(),
        'standard_codes_no_promotion': standard.to_numpy(),
        'morphology_anchors': anchor.to_numpy(),
        'dated_kernel_anchors': (anchor & dwd).to_numpy(),
        'assessed_morphology_anchors': (anchor & visit).to_numpy(),
        'assessed_nonterminal_morphology_anchors': (anchor & visit & frame.stage.ne('R6')).to_numpy(),
        'assessed_standard_codes_no_promotion': (standard & visit).to_numpy(),
        'assessed_nonstandard_codes': (~frame.standard_native_code & visit & native).to_numpy(),
    }


def summarize_errors(frame, errors, replicates=2000):
    """Equal-record scores and paired model-minus-beta differences in one draw set."""
    errors = np.asarray(errors, float)
    if errors.shape != (len(frame), len(FAMILIES)) or not np.isfinite(errors).all():
        raise ValueError('Aligned common-finite errors required')
    beta = FAMILIES.index('nonlinear_T')
    differences = [abs(errors[:, j]) - abs(errors[:, beta]) for j in range(len(FAMILIES)) if j != beta]
    signed = [errors[:, j] - errors[:, beta] for j in range(len(FAMILIES)) if j != beta]
    values = np.column_stack([abs(errors), errors, *differences, *signed])
    estimates = clustered_estimates(frame, values, replicates=replicates)
    rows, paired = [], []
    for k, metric in enumerate(['mae_days', 'bias_days']):
        for j, family in enumerate(FAMILIES):
            rows.append(dict(family=family, metric=metric, **estimates[k * len(FAMILIES) + j]))
        for j, family in enumerate(f for f in FAMILIES if f != 'nonlinear_T'):
            paired.append(dict(family=family, baseline='nonlinear_T', metric=metric,
                **estimates[2 * len(FAMILIES) + k * (len(FAMILIES)-1) + j]))
    scores = pd.DataFrame(rows)
    rank = scores[scores.metric.eq('mae_days')].set_index('family').value.rank(method='min')
    scores['mae_rank'] = scores.family.map(rank)
    return scores, pd.DataFrame(paired)


def temporal_errors(schedule, stages, days, assessments):
    """Respect the date-error and stage-occupancy operators for identical schedules."""
    schedule, stages, days = np.asarray(schedule, float), np.asarray(stages, int), np.asarray(days, float)
    error = schedule[np.arange(len(days)), stages] - days
    visit_error = stage_interval_error(schedule, stages, days)
    error[np.asarray(assessments, bool)] = visit_error[np.asarray(assessments, bool)]
    return error


def interval_decomposition(days, beta_lower, beta_upper, model_lower, model_upper):
    """Symmetric centre/width attribution of assessment-distance improvement."""
    values = interval_effects(days, beta_lower, beta_upper, model_lower, model_upper)
    return dict(beta_error=values['base_mae'], model_error=values['model_mae'],
        mae_change=values['mae_change'], centre_contribution=values['center_mae'],
        width_contribution=values['width_mae'])


def native_windows(labels):
    """Pair recorded R1/R3 dates from either source under the same date policy."""
    native = labels[labels.stage.isin(['R1', 'R3']) & ~labels.monotonic_adjusted].copy()
    if native.duplicated(['u', 'stage']).any():
        raise ValueError('Duplicate recorded stage date in a planting sequence')
    wide = native.pivot(index='u', columns='stage', values='elapsed_days').reindex(columns=['R1', 'R3'])
    wide = wide.dropna().rename(columns={'R1': 'observed_start', 'R3': 'observed_end'})
    if len(wide) and ((wide.observed_start < 0) | (wide.observed_end > 367) |
                     (wide.observed_end < wide.observed_start)).any():
        raise ValueError('Reversed or out-of-weather recorded stage window')
    return wide[wide.observed_end > wide.observed_start].copy()


def integrate_native_exposure(tmax, start, end, threshold):
    """Fractional-day threshold count from a prefix integral, with no clipping."""
    tmax, start, end = np.asarray(tmax, float), np.asarray(start, float), np.asarray(end, float)
    if tmax.ndim != 2 or start.shape != (len(tmax),) or end.shape != start.shape:
        raise ValueError('Aligned daily weather and window boundaries required')
    if (not np.isfinite(tmax).all() or not np.isfinite(np.c_[start, end]).all()
            or (start < 0).any() or (end <= start).any() or (end > tmax.shape[1]).any()):
        raise ValueError('Invalid exposure window; no boundary clipping allowed')
    hot = (tmax >= threshold).astype(float)
    prefix = np.c_[np.zeros(len(tmax)), hot.cumsum(axis=1)]
    rows = np.arange(len(tmax))
    def integral(at):
        day = np.floor(at).astype(int)
        return prefix[rows, day] + (at-day) * hot[rows, np.minimum(day, hot.shape[1]-1)]
    return integral(end) - integral(start)


def _write_csv(folder, name, value):
    path = folder / name
    value.to_csv(path, index=False, compression={'method': 'gzip', 'mtime': 0} if name.endswith('.gz') else None)
    return sha(path)


def _score_subsets(frame, replicates):
    scores, paired, support = [], [], []
    for protocol, group in frame.groupby('protocol', sort=True):
        for cohort, mask in cohort_masks(group).items():
            eligible = group.loc[mask]
            q = eligible[eligible.five_model_common_finite]
            support.append(dict(protocol=protocol, cohort=cohort, eligible_records=len(eligible),
                scored_records=len(q), weather_cells=q.weather_cell.nunique(),
                chronology_promoted=int(eligible.monotonic_adjusted.sum()),
                nonstandard_codes=int((~eligible.standard_native_code).sum()),
                source_counts=json.dumps(q.source.value_counts().to_dict(), sort_keys=True)))
            if q.empty:
                continue
            a, b = summarize_errors(q, q[ERRORS].to_numpy(float), replicates)
            scores.append(a.assign(protocol=protocol, cohort=cohort))
            paired.append(b.assign(protocol=protocol, cohort=cohort))
        for (source, code, target), q in group[group.five_model_common_finite].groupby(
                ['source', 'native_code', 'native_target'], sort=True):
            a, b = summarize_errors(q, q[ERRORS].to_numpy(float), min(replicates, 1000))
            label = f'native_event_{source}_{code:g}'
            scores.append(a.assign(protocol=protocol, cohort=label, native_code=code,
                                   source=source, native_target=target))
            paired.append(b.assign(protocol=protocol, cohort=label, native_code=code,
                                   source=source, native_target=target))
    return pd.concat(scores, ignore_index=True), pd.concat(paired, ignore_index=True), pd.DataFrame(support)


def _replay_predictions(frame, base, inputs):
    """Independently recompute the five error operators from saved schedules."""
    parts, decomposition = [], []
    for case, q in frame.groupby('case', sort=True):
        path = base / 'fits' / case / 'stage_schedules.npz'
        inputs[str(path)] = sha(path)
        with np.load(path) as archive:
            if tuple(archive['stage_order']) != STAGES:
                raise ValueError('Archived schedule stage order differs')
            lookup = pd.Index(archive['u'])
            if not lookup.is_unique:
                raise ValueError('Repeated unit identity in schedule')
            at = lookup.get_indexer(q.u)
            if (at < 0).any():
                raise ValueError('Target unit absent from schedule')
            stages, days = q.stage_index.to_numpy(int), q.elapsed_days.to_numpy(float)
            is_visit = q.source.eq('C2D2').to_numpy()
            schedules = {family: archive[family][at].astype(float) for family in FAMILIES}
        q = q.copy()
        for family, schedule in schedules.items():
            error = temporal_errors(schedule, stages, days, is_visit)
            np.testing.assert_allclose(error, q[family+'_error_days'], atol=2e-10, rtol=0, equal_nan=True)
            q[family+'_error_days'] = error
        q['five_model_common_finite'] = np.isfinite(q[ERRORS].to_numpy(float)).all(axis=1)
        parts.append(q)
        nonterminal = is_visit & (stages < len(STAGES)-1) & q.five_model_common_finite.to_numpy()
        bounds = {family: (values[np.arange(len(q)), stages],
            values[np.arange(len(q)), np.minimum(stages+1, len(STAGES)-1)]) for family, values in schedules.items()}
        common = nonterminal & np.isfinite(np.c_[*[a for pair in bounds.values() for a in pair]]).all(axis=1)
        d = q.loc[common, ['label_id','u','unit','weather_cell','protocol','native_code',
                          'morphology_anchor','standard_native_code','chronology_unchanged']].copy()
        beta_lower, beta_upper = (a[common] for a in bounds['nonlinear_T'])
        model_lower, model_upper = (a[common] for a in bounds['residual_MLP'])
        for key, value in interval_decomposition(days[common], beta_lower, beta_upper,
                                                model_lower, model_upper).items():
            d[key] = value
        decomposition.append(d)
    return pd.concat(parts, ignore_index=True), pd.concat(decomposition, ignore_index=True)


def _interval_scores(records, replicates):
    rows = []
    metrics = ['beta_error', 'model_error', 'mae_change', 'centre_contribution', 'width_contribution']
    for protocol, group in records.groupby('protocol', sort=True):
        groups = [('all_nonterminal_assessments', group),
            ('morphology_anchor_assessments', group[group.morphology_anchor & group.chronology_unchanged]),
            ('standard_code_assessments', group[group.standard_native_code & group.chronology_unchanged])]
        for cohort, q in groups:
            if q.empty:
                continue
            np.testing.assert_allclose(q.centre_contribution+q.width_contribution, q.mae_change, atol=1e-10)
            estimates = clustered_estimates(q, q[metrics].to_numpy(float), replicates)
            rows.extend(dict(protocol=protocol, cohort=cohort, metric=metric, **estimate)
                        for metric, estimate in zip(metrics, estimates))
    return pd.DataFrame(rows)


def _native_exposure(labels, predictions, base, inputs, replicates):
    """Evaluate pooled recorded flowering-to-milk windows and all five models."""
    observed = native_windows(labels)
    unit_path = dataset_file(base, 'units.csv.gz')
    inputs[str(unit_path)] = sha(unit_path)
    units = pd.read_csv(unit_path, low_memory=False).set_index('u', drop=False)
    path = dataset_file(base, 'native_inputs.npz')
    inputs[str(path)] = sha(path)
    with open_native_inputs(path) as arrays:
        tmax = arrays['raw'][:, :, 1]
        lengths = arrays['lengths']
    parts, eligibility, scores, paired = [], [], [], []
    for case, q in predictions.groupby('case', sort=True):
        protocol = q.protocol.iloc[0]
        eligible = observed.loc[observed.index.intersection(q.u.unique())]
        meta = units.loc[eligible.index, ['u','unit','source','weather_cell','year','sowing_date','en_zone','country']].copy()
        meta['observed_start'], meta['observed_end'] = eligible.observed_start, eligible.observed_end
        meta['protocol'], meta['case'] = protocol, case
        schedule_path = base / 'fits' / case / 'stage_schedules.npz'
        with np.load(schedule_path) as archive:
            at = pd.Index(archive['u']).get_indexer(meta.u)
            if (at < 0).any():
                raise ValueError('Native event unit absent from archived test schedules')
            schedules = {family: archive[family][at].astype(float) for family in FAMILIES}
        availability = []
        for family, values in schedules.items():
            start, end = values[:, STAGES.index('R1')], values[:, STAGES.index('R3')]
            available = np.isfinite(start) & np.isfinite(end) & (start >= 0) & (end > start) & (end <= lengths[meta.u])
            availability.append(available)
            meta[family+'_start'], meta[family+'_end'] = start, end
            meta[family+'_window_available'] = available
        common = np.logical_and.reduce(availability)
        eligibility.append(meta.assign(common_finite=common))
        selected = meta.loc[common].copy()
        for threshold in [25, 30, 35]:
            weather = tmax[selected.u.to_numpy(int)]
            observed_exposure = integrate_native_exposure(weather, selected.observed_start,
                                                         selected.observed_end, threshold)
            for family in FAMILIES:
                predicted_exposure = integrate_native_exposure(weather, selected[family+'_start'],
                                                               selected[family+'_end'], threshold)
                selected[family+'_exposure_error_days'] = predicted_exposure - observed_exposure
                selected[family+'_exposure_days'] = predicted_exposure
            selected['observed_exposure_days'], selected['threshold_c'] = observed_exposure, threshold
            parts.append(selected.copy())
    exposure = pd.concat(parts, ignore_index=True)
    for (protocol, threshold), q in exposure.groupby(['protocol','threshold_c'], sort=True):
        error = q[[f+'_exposure_error_days' for f in FAMILIES]].to_numpy(float)
        a,b = summarize_errors(q, error, replicates)
        scores.append(a.assign(protocol=protocol, threshold_c=threshold, outcome='native_window_exposure'))
        paired.append(b.assign(protocol=protocol, threshold_c=threshold, outcome='native_window_exposure'))
        start = q[[f+'_start' for f in FAMILIES]].to_numpy(float)-q.observed_start.to_numpy()[:,None]
        end = q[[f+'_end' for f in FAMILIES]].to_numpy(float)-q.observed_end.to_numpy()[:,None]
        # Both endpoint errors contribute equal weight within each planting sequence.
        metrics = np.c_[.5*(abs(start)+abs(end)), .5*(start+end),
            .5*(abs(start[:,3])+abs(end[:,3])-abs(start[:,1])-abs(end[:,1])),
            .5*(start[:,3]+end[:,3]-start[:,1]-end[:,1])]
        est = clustered_estimates(q, metrics, replicates)
        # Boundary errors are independent of threshold; retain them once.
        if threshold == 30:
            rows=[]
            for k,metric in enumerate(['mae_days','bias_days']):
                rows.extend(dict(family=f, metric=metric, **est[k*len(FAMILIES)+j]) for j,f in enumerate(FAMILIES))
            scores.append(pd.DataFrame(rows).assign(protocol=protocol, threshold_c=np.nan,
                                                  outcome='native_window_boundary'))
            paired.append(pd.DataFrame([dict(family='residual_MLP',baseline='nonlinear_T',metric=m,
                **est[2*len(FAMILIES)+j]) for j,m in enumerate(['mae_days','bias_days'])]).assign(
                    protocol=protocol,threshold_c=np.nan,outcome='native_window_boundary'))
    return exposure, pd.concat(eligibility,ignore_index=True), pd.concat(scores,ignore_index=True), pd.concat(paired,ignore_index=True)


def run(base=BASE, destination=DESTINATION, replicates=2000):
    base, destination = Path(base), Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    if not isinstance(replicates, int) or replicates < 0:
        raise ValueError('Nonnegative integer resampling count required')
    label_path = dataset_file(base,'labels.csv.gz')
    crosswalk_path = ROOT/'data/phen_ob/dwd_c2d2_iowa_qc_20261029/bbch_iowa_crosswalk.csv'
    prediction_path = base/'analysis/day_predictions.csv.gz'
    inputs = {str(path):sha(path) for path in [label_path,crosswalk_path,prediction_path,Path(__file__)]}
    labels = pd.read_csv(label_path,low_memory=False)
    targets = annotate_targets(labels,pd.read_csv(crosswalk_path))
    raw = pd.read_csv(prediction_path,low_memory=False)
    raw = raw[raw.protocol.isin(PROTOCOLS)].copy()
    if set(raw.protocol) != set(PROTOCOLS):
        raise ValueError('Spatial and temporal2011 independent predictions required')
    frame = join_predictions(raw,targets)
    frame, intervals = _replay_predictions(frame,base,inputs)
    scores,paired,support = _score_subsets(frame,replicates)
    interval_scores = _interval_scores(intervals,replicates)
    exposure,eligible,exposure_scores,exposure_paired = _native_exposure(labels,frame,base,inputs,replicates)
    # The complete source criteria, rather than only a retained-stage name, travel with numerical evidence.
    counts = targets.groupby(['source','native_code','native_target','stage','conversion_basis',
        'conversion_confidence','standard_native_code','morphology_anchor'],dropna=False).size().reset_index(name='records')
    definitions = targets[['label_id','source','u','unit','weather_cell','stage','stage_index',
        'elapsed_days','BBCH_selected','Iowa_raw','monotonic_adjusted','chronology_unchanged',
        'native_target','operator','standard_native_code','morphology_anchor','exact_iowa_equivalence',
        'conversion_basis','conversion_confidence','source_locator']]
    record_columns = ['protocol','case','label_id','u','unit','source','weather_cell','stage','stage_index',
        'native_code','morphology_anchor','standard_native_code','chronology_unchanged','five_model_common_finite',*ERRORS]
    outputs = {
        'target_definitions.csv.gz':definitions,'native_criteria_counts.csv':counts,
        'matched_error_records.csv.gz':frame[record_columns],'cohort_support.csv':support,
        'scores.csv':scores,'paired_contrasts.csv':paired,
        'interval_decomposition_records.csv.gz':intervals,'interval_decomposition_scores.csv':interval_scores,
        'native_exposure_records.csv.gz':exposure,'native_exposure_eligibility.csv.gz':eligible,
        'native_exposure_scores.csv':exposure_scores,'native_exposure_paired.csv':exposure_paired,
    }
    checksums = {name:_write_csv(destination,name,value) for name,value in outputs.items()}
    variables = dict(
        target_definitions='One row per retained original label. native_code is archived BBCH; native_target is source criterion; morphology_anchor identifies a conservative documented correspondence, not exact timing equivalence.',
        scores='Equal-record MAE and signed bias in days; rows in a cohort use identical finite errors under all five models; rank1 is smallest MAE.',
        paired_contrasts='Model-minus-beta differences in per-record absolute error or signed error; negative MAE difference is improvement.',
        intervals='Nonterminal assessments with finite lower/upper boundaries under every model; centre+width equals total MLP-minus-beta MAE change.',
        native_exposure='Pooled DWD and C2D2 recorded R1-to-R3 dates; no distinction between stage-onset and visit dates; thresholds25/30/35 C; count and errors in fractionally weighted days. All models use identical weather and paired recorded dates. Legacy native_exposure filenames are retained for compatibility.',
        uncertainty=f'{replicates} whole-weather-cell paired bootstrap draws; all years, sources and models within a selected cell remain together; fixed models, folds and source processing.',
    )
    variable_path=destination/'variables.json';variable_path.write_text(json.dumps(variables,indent=2)+'\n')
    checksums[variable_path.name]=sha(variable_path)
    def select(data,**conditions):
        mask=np.ones(len(data),bool)
        for key,value in conditions.items():mask &= data[key].eq(value).to_numpy()
        return data.loc[mask].replace({np.nan:None}).to_dict('records')
    summary = dict(complete=True, primary_fits_changed=False, model_training_performed=False,
        source_records=len(targets),chronology_promoted_records=int(targets.monotonic_adjusted.sum()),
        nonstandard_source_records=int((~targets.standard_native_code).sum()),
        morphology_anchor_records=int((targets.morphology_anchor&targets.chronology_unchanged).sum()),
        protocols=list(PROTOCOLS),families=list(FAMILIES),bootstrap_replicates=replicates,
        cohort_definitions={key:key.replace('_',' ') for key in cohort_masks(targets)},
        biological_interpretation='Native source events remain primary targets. Morphology anchors are documented conservative correspondences, not proof of equal population thresholds or exact Iowa stage timing. No native female-silking event is established by DWD BBCH61, and no dent observation is established by BBCH85.',
        sensitivity_interpretation='Post-fit target restriction tests score/ranking robustness to evaluation definitions; it does not remove approximate observations from the fitted models or identify physiological parameters.',
        exposure_interpretation='Exposure validation pools DWD and C2D2 recorded flowering-to-milk dates under identical eligibility and date treatment. Every location with a valid recorded pair is eligible, regardless of country or observation role. Exposure indicators do not estimate crop injury.',
        source_operator_scores=select(scores,cohort='native_dated_events')+select(scores,cohort='assessment_compatibility'),
        primary_MLP_contrasts=select(paired,family='residual_MLP',metric='mae_days'),
        interval_MLP_decomposition=interval_scores.replace({np.nan:None}).to_dict('records'),
        native_exposure_cohorts=[dict(protocol=protocol, eligible=len(q),
            common=int(q.common_finite.sum()), eligible_weather_cells=q.weather_cell.nunique(),
            common_weather_cells=q.loc[q.common_finite,'weather_cell'].nunique(),
            eligible_by_source=q.source.value_counts().to_dict(),
            common_by_source=q.loc[q.common_finite,'source'].value_counts().to_dict(),
            common_countries=sorted(q.loc[q.common_finite,'country'].unique().tolist()))
            for protocol,q in eligible.groupby('protocol',sort=True)],
        native_exposure_primary=select(exposure_scores,threshold_c=30),
        native_exposure_paired=select(exposure_paired,family='residual_MLP',threshold_c=30),
        input_sha256=inputs,output_sha256=checksums,
    )
    (destination/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',type=Path,default=BASE)
    parser.add_argument('--output',type=Path,default=DESTINATION)
    parser.add_argument('--replicates',type=int,default=2000)
    args=parser.parse_args()
    result=run(args.base,args.output,args.replicates)
    print(json.dumps({key:result[key] for key in ['complete','source_records','chronology_promoted_records',
        'nonstandard_source_records','morphology_anchor_records','native_exposure_cohorts']}))
