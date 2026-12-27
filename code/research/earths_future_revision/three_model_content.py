"""Reframe the manuscript around thermal response and a learned beta correction.

Apply after ``supplement_focus.integrate``. Reported values are read from the
scoped three-model evidence; no estimates from the previous model ensemble are
used as substitutes when the scoped evidence is missing. This module neither
changes fitted models nor writes publication files.
"""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import json
import re

import numpy as np
import pandas as pd

from .three_model_config import BETA_PAIR, EVIDENCE, FAMILIES, OUT, ZONES


def _read(folder, name):
    path = OUT / folder / (name + '.csv')
    if not path.is_file():
        raise FileNotFoundError(f'Three-model manuscript requires {path}')
    proof = json.loads((path.parent / 'verification.json').read_text())
    expected = proof.get('output_sha256', {}).get(path.name,
        proof.get('output_sha256', {}).get(str(path)))
    if not proof.get('complete') or expected != sha256(path.read_bytes()).hexdigest():
        raise ValueError(f'Three-model manuscript requires verified evidence: {path}')
    return pd.read_csv(path)


def _where(frame, **criteria):
    selected = frame
    for key, value in criteria.items():
        if key not in selected:
            raise ValueError(f'Missing evidence column {key}')
        selected = selected[selected[key].eq(value)]
    return selected


def _one(frame, **criteria):
    selected = _where(frame, **criteria)
    if len(selected) != 1:
        raise ValueError(f'Expected one evidence row for {criteria}; found {len(selected)}')
    return selected.iloc[0]


def _number(value, *, signed=False):
    value = float(value)
    if not np.isfinite(value):
        raise ValueError('A manuscript estimate must be finite')
    return (f'{value:+.2f}' if signed else f'{value:.2f}').replace('-', '−')


def _range(values):
    values = np.asarray(values, dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError('A manuscript range must have finite evidence')
    return f'{_number(values.min())}–{_number(values.max())}'


def _ci(row, value='value', low='low', high='high', *, signed=False):
    estimate, lower, upper = (float(row[k]) for k in (value, low, high))
    if not lower <= estimate <= upper:
        raise ValueError('Interval does not contain its manuscript estimate')
    return (f'{_number(estimate, signed=signed)} d '
            f'(95% interval {_number(lower, signed=signed)} to '
            f'{_number(upper, signed=signed)} d)')


def _share(row, key):
    return f'{100 * float(row[key + "_share"]):.1f}%'


def _families(frame, key='family', expected=FAMILIES):
    if set(frame[key]) != set(expected):
        raise ValueError(f'Three-model content found unexpected {key} support')


def _load():
    historical_names = ('overall_scores', 'regional_means', 'regional_spread',
        'regional_effects', 'regional_interactions', 'contribution_summary',
        'joint_means', 'quadrant_fractions', 'window_prediction_scores')
    historical = {name: _read('historical', name) for name in historical_names}
    climate = {name: _read('climate', name) for name in (
        'regional_ensemble_responses', 'regional_gcm_responses', 'factorial_components')}
    for name in ('overall_scores', 'regional_means', 'window_prediction_scores'):
        _families(historical[name])
    for name, size in (('regional_effects', 60), ('regional_interactions', 54)):
        frame = historical[name]
        _families(frame, expected=('T', 'residual_MLP'))
        if not frame.family_size.eq(size).all():
            raise ValueError(f'{name} must recompute the simultaneous family of {size}')
        expected_methods = {'weather_cell', 'block50_origin0', 'block50_origin25',
                            'block100_origin0', 'block100_origin50'}
        if set(frame.method) != expected_methods:
            raise ValueError('Regional spatial sensitivities are incomplete')
        if not frame.groupby('method').size().eq(size).all():
            raise ValueError('Regional simultaneous families have missing or repeated rows')
        if not np.isfinite(frame[['value', 'low', 'high', 'critical']]).all().all():
            raise ValueError('Regional bands must be finite')
    means = _where(historical['regional_means'], en_zone='all')
    if not means.sequences.eq(52669).all() or not means.locations.eq(4521).all():
        raise ValueError('Historical manuscript support must remain 52,669 / 4,521')
    for protocol, sequences, locations in (('spatial', 22887, 1978),
                                           ('temporal_2011', 7593, 1193)):
        frame = _where(historical['joint_means'], protocol=protocol, threshold_c=30,
                       en_zone='all')
        if (frame.empty or not frame.sequences.eq(sequences).all() or
                not frame.observation_locations.eq(locations).all()):
            raise ValueError('Recorded-window manuscript support changed')
    for name, frame in climate.items():
        if set(frame.role) != {'three_models', 'beta_pair'}:
            raise ValueError(f'{name} must compare the selected three and beta pair')
        complete = _where(frame, en_zone='all')
        if not complete.sites.eq(4030).all():
            raise ValueError('Future manuscript comparisons must use identical 4,030 locations')
    components = climate['factorial_components']
    for role, count in (('three_models', 3), ('beta_pair', 2)):
        frame = _where(components, role=role)
        if not frame.models.eq(count).all() or not frame.gcms.eq(5).all():
            raise ValueError('Incorrect finite-ensemble dimension')
        np.testing.assert_allclose(frame[['gcm_share', 'phenology_share',
            'interaction_share']].sum(axis=1), 1., atol=1e-10)
    return historical, climate


def _hotspot_counts(gcm, scenario, *, role='three_models', outcome='future_exposure_d'):
    frame = _where(gcm, role=role, scenario=scenario, threshold_c=30)
    frame = frame[frame.en_zone.ne('all')]
    expected = 15 if role == 'three_models' else 10
    groups = list(frame.groupby(['gcm', 'family']))
    if len(groups) != expected or any(set(q.en_zone) != set(ZONES) for _, q in groups):
        raise ValueError('Regional hotspot comparison has incomplete combinations')
    counts = {zone: 0 for zone in ZONES}
    for _, q in groups:
        maximum = float(q[outcome].max())
        for zone in q.loc[np.isclose(q[outcome], maximum, rtol=0., atol=1e-10), 'en_zone']:
            counts[zone] += 1
    return counts, expected


def _model_values(frame, column):
    names = {'T': 'linear thermal', 'nonlinear_T': 'beta thermal', 'residual_MLP': 'beta + MLP'}
    values = [f'{_number(_one(frame, family=family)[column])} d for {names[family]}' for family in FAMILIES]
    return ', '.join(values[:-1]) + ' and ' + values[-1]


def _blocks_sentence(interactions):
    descriptions = []
    for metric, label in (('start_d', 'flowering'), ('duration_d', 'duration')):
        rows = _where(interactions, en_zone='MDS', family='T', metric=metric)
        blocks = rows[rows.method.ne('weather_cell')]
        significant = ((blocks.low > 0) | (blocks.high < 0))
        count = int(significant.sum())
        extent = 'all four' if count == 4 else f'{count} of four'
        descriptions.append(f'{extent} {label} block sensitivities')
    mlp = _where(interactions, en_zone='MDS', family='residual_MLP', metric='duration_d')
    blocks = mlp[mlp.method.ne('weather_cell')]
    uncertain = int(((blocks.low <= 0) & (blocks.high >= 0)).sum())
    return ('The linear contrasts excluded zero in ' + ' and '.join(descriptions) +
            f'; the MLP duration interaction included zero in {uncertain} of four '
            'block sensitivities (Fig. S1).')


def _scope_equation_definitions(content):
    def scope(value):
        if isinstance(value, str):
            return value.replace('all five models', 'all three models').replace(
                'RF/MLP adjacent-arrival reversals', 'MLP adjacent-arrival reversals')
        if isinstance(value, dict):
            return {key: scope(item) for key, item in value.items()}
        if isinstance(value, list):
            return [scope(item) for item in value]
        return value
    for key in ('equation_key', 'equation_definitions', 'metric_definition_overrides',
                'publication_equation_definitions', 'diagnostic_equations'):
        if key in content:
            content[key] = scope(content[key])


def _check_prose(article, supplement):
    if len(article['abstract'].split()) > 250:
        raise ValueError('Abstract exceeds 250 words')
    if len(article['plain_language_summary'].split()) > 200:
        raise ValueError('Plain Language Summary exceeds 200 words')
    if len(article['key_points']) != 3 or any(len(p) > 140 for p in article['key_points']):
        raise ValueError('Three key points of at most 140 characters are required')
    if len(article['figure_stems']) != 7 or len(supplement['figure_stems']) != 6:
        raise ValueError('Preserve seven main and six supplementary figures')
    text = json.dumps([article['abstract'], article['key_points'],
        article['plain_language_summary'], article['sections'], supplement['sections'],
        article['tables'], supplement['tables']], ensure_ascii=False)
    forbidden = r'\b(?:RF|Transformer|residual_RF|thermal_transformer)\b|all five models|four-model|five-model|4,279|4279'
    if re.search(forbidden, text, flags=re.I):
        raise ValueError('Retired model or cohort claim remains in manuscript prose')
    equations = supplement.get('publication_equation_latex', {})
    if set(equations) != {f'S{i}' for i in range(1, 9)}:
        raise ValueError('Retain all eight supplementary equations')


def integrate(article, supplement):
    """Return complete, evidence-backed content for the author-selected models."""
    article, supplement = deepcopy(article), deepcopy(supplement)
    equations = deepcopy(supplement.get('publication_equation_latex'))
    historical, climate = _load()
    overall = historical['overall_scores']
    regional = historical['regional_means']
    spreads = historical['regional_spread']
    interactions = historical['regional_interactions']
    contributions = historical['contribution_summary']
    joint = historical['joint_means']
    quadrants = historical['quadrant_fractions']
    window = historical['window_prediction_scores']
    future = climate['regional_ensemble_responses']
    factorial = climate['factorial_components']

    def mean_range(zone, metric, families=FAMILIES):
        q = _where(regional, en_zone=zone)
        return _range(q.loc[q.family.isin(families), metric])

    def spread(zone, metric, ensemble='three_models', column='range_of_regional_means_d'):
        return _number(_one(spreads, en_zone=zone, metric=metric, ensemble=ensemble)[column])

    def contribution(zone, metric, ensemble='three_models'):
        return _number(_one(contributions, protocol='model_spread', threshold_c=30,
            en_zone=zone, metric=metric, ensemble=ensemble).value)

    def gain(protocol):
        return _one(joint, protocol=protocol, threshold_c=30, en_zone='all',
                    family='residual_MLP', timing_metric='flowering')

    def component(scenario='ssp585', threshold=30, role='three_models'):
        return _one(factorial, role=role, scenario=scenario, threshold_c=threshold, en_zone='all')

    def future_rows(scenario, zone='all', role='three_models'):
        return _where(future, role=role, scenario=scenario, threshold_c=30, en_zone=zone)

    accuracy = {protocol: _where(overall, protocol=protocol, metric='mae_days')
                for protocol in ('random', 'spatial', 'temporal_2011')}
    if any(len(q) != 3 for q in accuracy.values()):
        raise ValueError('Three models must contribute each pooled MAE comparison')
    expected_records = {'random': 218901, 'spatial': 218728, 'temporal_2011': 80273}
    if any(not q.observations.eq(expected_records[protocol]).all()
           for protocol, q in accuracy.items()):
        raise ValueError('Pooled common-record populations must remain unchanged')
    spatial_gain, temporal_gain = gain('spatial'), gain('temporal_2011')
    linear_start = _one(interactions, method='weather_cell', en_zone='MDS',
                         family='T', metric='start_d')
    linear_duration = _one(interactions, method='weather_cell', en_zone='MDS',
                            family='T', metric='duration_d')
    block_sentence = _blocks_sentence(interactions)
    c3, c2 = component(), component(role='beta_pair')
    hotspot245, total245 = _hotspot_counts(climate['regional_gcm_responses'], 'ssp245')
    hotspot585, total585 = _hotspot_counts(climate['regional_gcm_responses'], 'ssp585')
    delta_hotspots, _ = _hotspot_counts(climate['regional_gcm_responses'], 'ssp585', outcome='change_d')
    dominant = {'gcm': 'climate forcing', 'phenology': 'phenology-model choice',
                'interaction': 'their interaction'}
    future585 = future_rows('ssp585')
    future245 = future_rows('ssp245')
    warm = pd.read_csv(EVIDENCE / 'calibration/warm_weather/direct_warm/scores.csv')
    warm_gain = _one(warm, source='all', model='residual_MLP', metric='mae_minus_beta_d')
    observed = _one(quadrants, protocol='spatial', threshold_c=30, en_zone='all',
        family='residual_MLP', timing_metric='flowering', quadrant='both_improve')
    opposing = _one(quadrants, protocol='spatial', threshold_c=30, en_zone='all',
        family='residual_MLP', timing_metric='flowering',
        quadrant='phenology_improves_exposure_worsens')

    article['abstract'] = (
        'The timing and duration of maize development determine which hot days fall within sensitive growth stages. '
        'We used 220,281 observations from 22 European countries to test a sequence of three model structures: '
        'linear thermal development, a nonlinear beta temperature response and a learned multilayer perceptron '
        '(MLP) correction to beta stage dates. '
        f'Pooled spatial mean absolute error was {_number(_one(accuracy["spatial"], family="T").value)} d '
        f'for linear thermal, {_number(_one(accuracy["spatial"], family="nonlinear_T").value)} d for beta thermal '
        f'and {_number(_one(accuracy["spatial"], family="residual_MLP").value)} d for beta + MLP, '
        'although these mixed-target scores did not establish universal transferability. '
        'On 52,669 shared historical sequences, model effects on flowering and flowering-to-milk duration varied '
        'regionally; large linear–beta contrasts persisted under simultaneous inference and spatial-block sensitivities. '
        'Better flowering-date predictions did not consistently improve recorded-window heat-exposure estimates. '
        f'Mean within-sequence exposure disagreement reached {spread("MDS", "hot_30_d", column="mean_sequence_range_d")} d '
        'in Mediterranean South. '
        'Five climate models drove fixed-management projections on 4,030 identical locations. '
        f'Under SSP5-8.5, exposure to daily maximum temperature ≥30 °C increased by '
        f'{_range(future585.change_d)} d across the three phenology models in 2041–2060 relative to 1995–2014. '
        f'Mediterranean South led future absolute exposure in {hotspot585["MDS"]} of {total585} model–climate '
        'combinations, while attribution of ensemble spread changed when linear thermal was removed. '
        'Regional stage development and ensemble membership therefore qualify the use of historical accuracy in climate-impact assessment.')
    article['key_points'] = [
        'Linear thermal, beta response and a learned beta correction reveal consequential regional stage-development differences.',
        'Better flowering-date accuracy does not consistently improve recorded-window heat-exposure accuracy.',
        'Future exposure magnitudes and spread depend on thermal response and the inclusion of the learned beta correction.']
    article['plain_language_summary'] = (
        'Maize flowering dates and the length of grain development determine which hot days the crop experiences. '
        'We compared three approaches using European observations: a linear thermal model, a curved temperature '
        'response and a neural correction to dates from the curved model. This sequence tests what changes when '
        'temperature response becomes more flexible and when a learned correction is added. The models differed '
        'substantially in some southern regions, even under the same weather. More accurate flowering dates did '
        'not consistently produce more accurate heat-exposure estimates because the other window boundary and '
        'the timing of hot spells also matter. Future simulations used five climate models at exactly the same '
        'locations for all comparisons. Southern Mediterranean locations had high absolute exposure, while the '
        'estimated size of changes and the relative contributions of climate and crop models depended on the '
        'tested model set. The beta model and its neural correction share a common basis, so they do not '
        'represent independent samples of possible crop responses. These exposure indicators do not estimate yield loss.')

    sections = {heading: paragraphs for heading, paragraphs in article['sections']}
    intro = sections['1. Introduction']
    intro[2] = (
        'Current phenology approaches represent these dates through temperature-response functions and successive '
        'stage requirements (Jones et al., 2017). Linear and nonlinear responses can produce different developmental '
        'rates, particularly near and above optimal temperatures (Kim et al., 2012; Kumudini et al., 2014; Wang et al., '
        '2015; Kang et al., 2024). A learned correction can additionally represent patterns left in process-model '
        'stage dates (Reichstein et al., 2019; Ou et al., 2025). Comparing a linear thermal model with a nonlinear '
        'beta response, then beta with its learned correction, separates two practical changes in model formulation. '
        'This ordered comparison tests their consequences for development and exposure without treating the models '
        'as independent samples of possible structures. Calibration and independent validation remain consequential '
        '(Wallach et al., 2021).')
    intro[4] = (
        'We asked how changing a linear thermal response to a nonlinear beta response, and then adding a learned '
        'beta-date correction, affects regional development and heat exposure. The objectives were to (i) establish '
        'overall historical prediction accuracy, (ii) estimate regional differences in flowering and flowering-to-milk '
        'duration, (iii) test whether better dates also improve recorded-window exposure, and (iv) quantify how '
        'climate forcing and phenology formulation contribute to future exposure spread. All comparisons preserve '
        'native target qualifications and explicitly matched support.')
    sections['2.1. Overall workflow'] = [
        'The workflow connects stage-date prediction with regional development and heat-exposure assessment '
        '(Fig. 1). Three existing fitted model families form the primary comparison: linear thermal, beta thermal '
        'and beta plus MLP correction. Their original fitted parameters remain unchanged. Target restrictions, '
        'beta-curvature and calendar controls, post-fit evaluation policies and a separately fitted warm-domain holdout '
        'qualify the historical comparisons. Historical validation and future exposure use the same fractional '
        'window-overlap calculation, with explicit populations and unresolved endpoints.']
    sections['2.2. Phenological observations and stage conversion'] = [
        p.replace('Source coverage is shown in Fig. 1.', 'Source coverage is shown in Fig. 2.')
        for p in sections['2.2. Phenological observations and stage conversion']]
    sections['2.4. Phenological models'] = [
        'The three models test a progression from a linear thermal response to nonlinear thermal response and '
        'then a learned correction to nonlinear-model dates (Fig. 1). Each predicts seventeen ordered outputs, '
        'with parameters shared across calibration locations and years within a split. Thermal models cross '
        'successive stage thresholds; the corrected model enforces nondecreasing output dates, with equal '
        'arrival times permitted. An Iowa output label does not establish an exact Iowa event where the native '
        'observation criterion differs.',
        'Linear thermal (T) uses a triangular temperature response, linear below and above the optimum. Beta '
        'thermal (nonlinear_T) follows Yin et al. (1995, Eq. 8b). Both retain fixed base, optimum and maximum '
        'temperatures of 8, 30 and 44 °C and directly calibrated positive stage thresholds. DWD thermal-time '
        'medians initialize the thresholds; joint optimization estimates their fitted values. Beta curvature '
        'is selected only within calibration data (Eqs. S2–S4). Thus the linear–beta comparison includes '
        'response shape and the jointly refitted stage requirements.',
        'The multilayer perceptron (residual_MLP; beta + MLP) estimates additive corrections to the same '
        'calibrated beta stage dates. Predictors comprise stage identity, beta dates, weather summaries available '
        'up to the baseline arrival, historical reference climate and sowing information. Three-fold cross-fitting '
        'within disjoint calibration groups supplies beta predictions for residual training. The correction '
        'shares the beta foundation and does not constitute an independent thermal response. Predictor definitions, '
        'ordering constraints and settings are provided in Section S6 and Table S3.']
    sections['2.5. Joint calibration and model selection'] = [
        'Each of the three models is calibrated separately within every outer validation split. An independent '
        '20% of eligible calibration groups selects settings and optimization duration before final fitting on '
        'all eligible calibration groups. Test observations are excluded from fitting, normalization and '
        'selection. Thermal models fit one vector of seventeen ordered stage thresholds per split, and beta '
        'curvature is selected on internal validation groups. The joint loss combines hierarchically weighted '
        'date MAE divided by 10 d and growth-assessment negative log likelihood weighted by 0.25 (Eq. S4). '
        'Disjoint-group beta teachers train the MLP correction. Calibration weights and observation operators '
        'are defined in Eqs. S5–S6 and Section S6.',
        'A separate control retains the five spatial memberships and expands beta curvature to 0.03125, '
        '0.0625, 0.125, 0.25, 0.5, 1, 2 and 4 under matched maximum budgets of 320 and 1,280 updates. '
        'A calendar comparator fits seventeen ordered elapsed-day thresholds with the same observation operators '
        'and objective but no temperature input. Candidate selection uses only internal calibration groups, '
        'first minimizing unavailable predictions and then weighted loss. These controls and their archived '
        'future sensitivities do not replace the original beta fits in the primary comparison (Section S4).',
        'Post-fit evaluation sensitivities assess the MLP correction under equal record, source, weather-cell '
        'and represented-zone weights, common source strata and source-specific evaluation (Fig. S5; Section S4). '
        'These policies change the evaluation estimand or support while retaining the same fitted predictions.']
    sections['2.7. Performance indicators and analysis'] = [
        'Mean absolute error (MAE) is the primary indicator; signed bias describes error direction, both in '
        'days (Eqs. 1–2; Willmott et al., 1985; Fox, 1981).',
        sections['2.7. Performance indicators and analysis'][1],
        sections['2.7. Performance indicators and analysis'][2].replace('all five models', 'all three models'),
        'Overall accuracy weights scored records equally and retains the same common-finite record identities '
        'for all three models. Paired whole-weather-cell bootstrap intervals retain repeated years and stages. '
        'Window analyses average sequences within source-specific observation location, then give locations '
        'equal weight. These estimands describe the retained observation mixture and represented locations, '
        'respectively; neither is weighted by European crop area (Section S1).',
        'Regional model-minus-beta effects use 4,000 shared positive weather-cell multiplier draws. '
        'Simultaneous 95% bands cover 60 regional effects: two comparisons × ten regions × three outcomes. '
        'A separate family contains 54 direct interactions against Atlantic Central: two comparisons × nine '
        'regions × three outcomes. Both critical values are recomputed for these declared families. '
        'Sensitivities keep whole cells within 50 and 100 km spatial blocks at two origins. Bands condition '
        'on saved fits and observed regional composition (Romano and Wolf, 2005; Section S1).',
        'The paired accuracy–exposure analysis uses identical recorded flowering and milk windows. Positive '
        'gains are beta absolute error minus comparison-model absolute error for flowering, duration or ≥30 °C '
        'exposure. Linear thermal and beta + MLP are each compared with beta. Shared weather-cell bootstrap '
        'draws provide pointwise intervals for equal-location joint means and location fractions. Four strict '
        'gain quadrants and five exact-tie categories retain every location (Section S2).']
    sections['2.8. Weather-exposure assessment'] = [
        'Historical exposure integrates fractional days with daily Tmax ≥30 °C between each predicted '
        'flowering-proxy (R1-labelled) and milk (R3-labelled) arrival (Eq. 3). All three models use identical '
        'daily weather and the same 52,669 positive finite windows at 4,521 observation locations; 25 and '
        '35 °C are threshold sensitivities. Sequence values are averaged within location before equal-location '
        'regional summaries (Section S3).',
        'Recorded-window exposure applies the same integral to the two recorded dates and weather. These '
        'dates retain source-specific meanings rather than establishing identical biological onsets. '
        'Symmetric fixed-weather accounting separates exposure changes due to flowering-date and duration '
        'changes. Signed contributions add exactly; their absolute magnitudes are not variance shares. '
        'Three-model accounting averages its three model pairs; beta-family accounting uses the single '
        'beta–MLP pair on identical sequences (Sections S2 and S3).']
    sections['2.9. SSP climate projections and model-component diagnostics'] = [
        'Five NASA NEX-GDDP-CMIP6 climate models drive 1995–2014 and 2041–2060 simulations under SSP2-4.5 and '
        'SSP5-8.5 (Thrasher et al., 2022). Sowing, fitted phenology parameters and historical reference-climate '
        'predictors remain fixed. Means are calculated independently within each period, then differenced '
        'within GCM, location and phenology model; years are not paired across periods. The primary '
        'three-model ensemble and the two-member beta-family sensitivity use the same 4,030 locations with '
        'complete flowering and milk endpoints across all GCMs, years, periods and exposure thresholds. '
        'Missing windows remain unavailable (Section S5).',
        'An exact crossed decomposition partitions variation in each regional GCM × phenology-model matrix '
        'of mean exposure changes into climate-model, phenology-model and interaction sums of squares. '
        'Absolute ensemble standard deviation in days accompanies shares. Comparing three models with beta '
        'and beta + MLP on identical locations isolates ensemble membership. Shared beta components limit '
        'structural independence. These are properties of the tested finite ensembles, not probabilities of '
        'total uncertainty (Yip et al., 2011; Section S5).']
    sections['3.1. Overall phenology accuracy'] = [
        f'Across seventeen harmonized outputs, pooled spatial MAE was {_model_values(accuracy["spatial"], "value")} '
        '(Fig. 3d). The linear-to-beta difference was '
        f'{_number(_one(accuracy["spatial"], family="T").value-_one(accuracy["spatial"], family="nonlinear_T").value)} d, '
        'and the additional beta-to-MLP difference was '
        f'{_number(_one(accuracy["spatial"], family="nonlinear_T").value-_one(accuracy["spatial"], family="residual_MLP").value)} d. '
        f'Across models, MAE ranged from {_range(accuracy["random"].value)} d in grouped random validation '
        f'and {_range(accuracy["temporal_2011"].value)} d in the later-year test. '
        f'Shared record counts were {int(accuracy["random"].observations.iloc[0]):,} in grouped random validation, '
        f'{int(accuracy["spatial"].observations.iloc[0]):,} in spatial validation and '
        f'{int(accuracy["temporal_2011"].observations.iloc[0]):,} in the later-year test. '
        'The linear-to-beta and beta-to-MLP comparisons describe the effect of response formulation and '
        'learned correction under each design. These equal-record scores combine dated-arrival errors and '
        'assessment-interval compatibility on identical finite records; they are not errors against '
        'identical biological onsets.',
        'Source and stage mixtures, fitting support and temporal coverage differ among validation designs. '
        'No marginal pooled ranking establishes universal transferability. Native-target restrictions, '
        'beta-calibration and calendar controls, post-fit evaluation policies and the independent warm-domain test '
        'qualify these scores (Section S4).']
    sections['3.2. Regional differences in flowering timing and duration'] = [
        'Model choice changed the sensitive window under identical weather on 52,669 spatial-test sequences '
        'at 4,521 observation locations (Fig. 4a–b). Sequences are first averaged within location. '
        f'Mediterranean South mean flowering dates ranged from {mean_range("MDS", "start_d")} d after sowing '
        f'and flowering-to-milk duration from {mean_range("MDS", "duration_d")} d. '
        f'The spans across the three regional means were {spread("MDS", "start_d")} and '
        f'{spread("MDS", "duration_d")} d, respectively, compared with {spread("ATC", "start_d")} and '
        f'{spread("ATC", "duration_d")} d in Atlantic Central. Alpine South had a duration span of '
        f'{spread("ALS", "duration_d")} d. Large date and duration differences therefore need not coincide.',
        'Direct interactions compare regional model effects rather than judging overlap between separate '
        'regional intervals (Fig. 4c–d). The Mediterranean South minus Atlantic Central interaction in '
        f'linear-minus-beta flowering was {_ci(linear_start)}; the duration interaction was '
        f'{_ci(linear_duration)}. These are simultaneous bands for the family of 54 interactions. '
        + block_sentence + ' The results describe observed regional mixtures and do not isolate intrinsic '
        'regional mechanisms from source, stage or climatic composition.']
    sections['3.3. Phenology accuracy gains do not consistently improve exposure accuracy'] = [
        'The paired spatial comparison retained 22,887 recorded windows at 1,978 observation locations '
        '(Fig. 5). The MLP correction changed mean flowering absolute error relative to beta by a gain of '
        f'{_ci(spatial_gain, "phenology_gain_days", "x_low", "x_high", signed=True)}, while the exposure '
        f'gain was {_ci(spatial_gain, "exposure_gain_days", "y_low", "y_high", signed=True)}. '
        'In 7,593 later-year windows at 1,193 locations, corresponding gains were '
        f'{_ci(temporal_gain, "phenology_gain_days", "x_low", "x_high", signed=True)} for flowering and '
        f'{_ci(temporal_gain, "exposure_gain_days", "y_low", "y_high", signed=True)} for exposure. '
        'Positive date gains can therefore coexist with worsening exposure error.',
        f'Among spatial locations, {100 * observed.fraction:.1f}% '
        f'(95% interval {100 * observed.low:.1f}–{100 * observed.high:.1f}%) improved both flowering and exposure, '
        f'whereas {100 * opposing.fraction:.1f}% ({100 * opposing.low:.1f}–{100 * opposing.high:.1f}%) '
        'improved flowering but worsened exposure. Exact exposure ties remain separate. These patterns '
        'describe agreement with recorded windows rather than a causal effect of date skill. Sparse '
        'southern recorded support limits extrapolation to the regions with the largest simulated '
        'differences. Absolute window and exposure errors are shown in Section S2.']
    sections['3.4. Model choice changes historical heat exposure'] = [
        'Historical exposure disagreement uses the same 52,669 sequences at 4,521 observation locations '
        '(Fig. 6c–d). Across the three models, equal-location mean ≥30 °C exposure ranged from '
        f'{mean_range("all", "hot_30_d")} d. Mean within-sequence model ranges reached '
        f'{spread("MDS", "hot_30_d", column="mean_sequence_range_d")} d in Mediterranean South and '
        f'{spread("MDN", "hot_30_d", column="mean_sequence_range_d")} d in Mediterranean North. '
        'These are differences between simulated windows, separate from recorded-window exposure error.',
        f'Regional mean exposure ranged from {mean_range("MDS", "hot_30_d")} d in Mediterranean South '
        f'and {mean_range("MDN", "hot_30_d")} d in Mediterranean North (Fig. 6a–b). '
        f'The beta-family pair retained a Mediterranean South range of '
        f'{mean_range("MDS", "hot_30_d", BETA_PAIR)} d on identical sequences. '
        f'In Alpine South, regional means ranged from {mean_range("ALS", "hot_30_d")} d despite the '
        'large duration span. Duration disagreement alone therefore does not determine heat exposure.',
        'Under symmetric fixed-weather accounting, mean absolute duration and flowering-date contributions '
        f'in Mediterranean South were {contribution("MDS", "abs_duration")} and '
        f'{contribution("MDS", "abs_timing")} d, respectively, compared with '
        f'{contribution("all", "abs_duration")} and {contribution("all", "abs_timing")} d across all '
        'retained locations (Fig. S4). The beta–MLP pair gave southern duration and date contributions '
        f'of {contribution("MDS", "abs_duration", "beta_pair")} and '
        f'{contribution("MDS", "abs_timing", "beta_pair")} d, reversing the descriptive ordering '
        'of the primary ensemble. The dominant contribution therefore depends on inclusion of linear '
        'thermal. Signed contributions can offset; '
        'absolute component magnitudes are neither additive variance shares nor crop-injury estimates.']
    sections['3.5. Future exposure and attribution depend on ensemble composition'] = [
        'On the identical 4,030-location cohort, the three-model GCM-forced 1995–2014 baseline exposure '
        f'ranged from {_range(future585.baseline_exposure_d)} d. Under SSP5-8.5, future ≥30 °C '
        f'exposure was {_model_values(future585, "future_exposure_d")}. Model-specific increases were '
        f'{_range(future585.change_d)} d; under SSP2-4.5 they were {_range(future245.change_d)} d '
        '(Fig. 7a–b). The beta-family pair retains the same locations and its shared beta basis.',
        f'For the primary three models under SSP5-8.5, phenology choice contributed {_share(c3, "phenology")} '
        f'of European exposure-change sum of squares, climate forcing {_share(c3, "gcm")} and interaction '
        f'{_share(c3, "interaction")}; ensemble SD was {_number(c3.ensemble_sd_d)} d. '
        f'Restricting the same locations to beta and beta + MLP gave phenology and climate shares of '
        f'{_share(c2, "phenology")} and {_share(c2, "gcm")}, with SD {_number(c2.ensemble_sd_d)} d '
        f'(Fig. 7d). The leading component changed from {dominant[c3.dominant_component]} to '
        f'{dominant[c2.dominant_component]}. These shares characterize the tested finite ensembles, '
        'whose members are dependent, and vary with threshold and pathway (Section S5).',
        f'Mediterranean South had the highest future absolute exposure in {hotspot245["MDS"]} of '
        f'{total245} combinations under SSP2-4.5 and {hotspot585["MDS"]} of {total585} under SSP5-8.5 '
        f'(Fig. 7c). Its SSP5-8.5 regional model means ranged from '
        f'{_range(future_rows("ssp585", "MDS").future_exposure_d)} d. '
        f'The region with the largest increase was not common to all combinations '
        f'({sum(count > 0 for count in delta_hotspots.values())} regions led at least one combination). '
        'Absolute exposure, exposure increase and attribution of spread therefore answer different questions.']
    sections['4.2. Regional contrasts and ensemble membership shape impact assessments'] = [
        'The linear-to-beta contrast changes both the thermal response and jointly fitted stage '
        'requirements; beta-to-MLP adds a correction learned from the available historical mixture. '
        'Direct regional interactions reveal where those changes differ from Atlantic Central. They do '
        'not remove differences in regional source, stage or climatic composition. Large linear contrasts '
        'persisted under neighboring-cell resampling, while the learned correction requires a more '
        'qualified interpretation. Its exposure effect depends on hot-day overlap at both boundaries.',
        'Attribution of future spread depends on the tested structural contrast. Comparing the three-model '
        'ensemble with its beta-family pair at identical locations shows how much the linear thermal '
        'formulation changes the balance of phenology and forcing contributions. The pair represents '
        'a nonlinear response with and without learned correction; its shared foundation limits '
        'independent structural information. Crop-model ensemble membership and geographic support '
        'should accompany any claim about the leading source of spread (Bassu et al., 2014; '
        'Wang et al., 2017; Yip et al., 2011).']
    sections['5. Conclusions'] = [
        'Changing a linear thermal response to beta development, then adding a learned beta-date '
        'correction, changes regional flowering, stage duration and heat exposure. Large regional '
        'linear contrasts persisted under simultaneous inference and spatial-block sensitivities. '
        'The learned correction did not consistently translate better flowering dates into better '
        'recorded-window exposure. Dates, duration and exposure therefore require joint evaluation.',
        'Future exposure magnitudes and the attribution of ensemble spread depend on the selected '
        'thermal formulations and correction, even on identical locations. Regional absolute '
        'exposure patterns can be more stable than exposure increases or component shares. '
        'Climate-impact assessments should report these regional development consequences, '
        'shared model components and common support alongside overall historical accuracy.']
    article['sections'] = [[heading, article['key_points'] if heading == 'Key Points' else
        [article['plain_language_summary']] if heading == 'Plain Language Summary' else sections[heading]]
        for heading, _ in article['sections']]

    old_supplement = {h: ps for h, ps in supplement['sections']}
    accounting = old_supplement['S3. Timing and duration explain historical exposure differences'][2]
    accounting = accounting.replace('one half of [', 'one half of {[').replace('−E(s0,d1)].', '−E(s0,d1)]}.').replace('−E(s1,d0)].', '−E(s1,d0)]}.')
    def window_ranges(protocol):
        return ', '.join(_range(_where(window, protocol=protocol, metric=metric).value)
                         for metric in ('flowering', 'milk', 'duration'))
    supplement['sections'] = [
        ['S1. Robustness of regional model-choice effects', [
            'The supplement tests the regional development and exposure consequences of the three '
            'selected models. The linear–beta comparison changes thermal formulation; beta–MLP '
            'tests a learned correction on its shared foundation. Supporting comparisons use identical '
            'locations and retain native observation criteria.',
            'The Mediterranean South minus Atlantic Central linear–beta interaction was '
            f'{_ci(linear_start)} for flowering and {_ci(linear_duration)} for duration. '
            'These intervals use the newly recomputed 54-interaction simultaneous family. ' + block_sentence,
            'Historical regional effects average sequences within observation location, then weight '
            'locations equally. Shared Exp(1) weather-cell multipliers produce 4,000 draws. The 60 '
            'regional effects and 54 direct interactions form separate simultaneous families. Their '
            '95th percentiles of maximum standardized deviations give separate critical values; '
            'bands are estimate ± critical value × bootstrap SD (Romano and Wolf, 2005). Whole '
            'cells remain intact under 50/100 km blocks at two origins. Block scales are '
            'sensitivities rather than estimated independence distances, and bands condition on '
            'saved fits and observed regional mixtures.']],
        ['S2. Recorded-window accuracy and heat-exposure agreement', [
            'Recorded-window cohorts retain 22,887 common spatial sequences at 1,978 observation '
            'locations and 7,593 later-year sequences at 1,193 locations. Both recorded boundaries '
            'receive the same date treatment across sources. DWD male-flowering onset is not '
            'female silking, and C2D2 assessments do not establish identical biological onsets.',
            'Fig. S2 retains absolute flowering, milk and duration errors for all three models. '
            f'Spatial mean absolute discrepancies span {window_ranges("spatial")} d, respectively; '
            f'later-year ranges are {window_ranges("temporal_2011")} d. The validation populations '
            'differ, so these ranges do not isolate a time or warming effect.',
            'Fig. S3 places ≥30 °C exposure MAE and signed bias on a common plane for the same '
            'three models. Main Fig. 5 compares linear and MLP gains against beta: positive values '
            'are smaller absolute errors. Sequence gains are averaged within location; shared '
            'weather-cell draws estimate both axes. Four strict quadrants and five exact-tie '
            'categories retain every location. Intervals are pointwise across comparisons. '
            'Modest mean exposure gains and sparse southern recorded support qualify inference '
            'from improved dates to accurate southern exposure.']],
        ['S3. Timing and duration explain historical exposure differences', [
            'Historical disagreement uses identical positive finite windows for all three models '
            'on 52,669 sequences at 4,521 observation locations. It compares predictions rather '
            'than errors against recorded windows. Within-sequence ranges are computed before '
            'location averaging and differ from spans across regional model means.',
            'For the three-model ensemble, Mediterranean South absolute duration and date '
            f'contributions are {contribution("MDS", "abs_duration")} and '
            f'{contribution("MDS", "abs_timing")} d (Fig. S4). The beta–MLP pair gives '
            f'{contribution("MDS", "abs_duration", "beta_pair")} and '
            f'{contribution("MDS", "abs_timing", "beta_pair")} d on the same sequences. '
            'Date contributions exceed duration contributions within that pair, whereas duration '
            'contributions are larger in the primary ensemble. '
            f'All-location values for the primary ensemble are {contribution("all", "abs_duration")} '
            f'and {contribution("all", "abs_timing")} d. Their signed effects may oppose; '
            'absolute magnitudes are not additive variance shares.',
            accounting,
            'Three pairwise contrasts enter primary model-disagreement accounting; one enters '
            'the beta-family sensitivity. Absolute contributions average across contrasts '
            'within sequence, sequences within location and equally across locations. '
            'Recorded-versus-simulated comparisons retain their own common spatial or later-year '
            'populations. Every swapped counterfactual window must be positive, finite and '
            'inside the weather horizon; boundaries are never clipped or imputed.']],
        ['S4. Native targets, source composition and transfer limits', [
            'Source and composition checks qualify the pooled scores. The common-date sensitivity '
            'uses arrival-minus-recorded-date error for both sources and compares equal records, '
            'sources, weather cells and represented zones. Common-support analyses equalize '
            'source–stage–zone strata and represented years. Source-balanced common support '
            'excludes Mediterranean environments, so it cannot independently validate native '
            'southern endpoints.',
            'Native dated events and occupancy assessments retain different meanings. The '
            'assessment score is distance to the simulated occupancy interval (Eq. S7); widening '
            'can improve compatibility without better boundary dates. In the finite nonterminal '
            'MLP diagnostic, widening accounted for 52.4% of spatial improvement and partly '
            'offset poorer later-year positioning (Eq. S8). Native-code and dated-kernel '
            'restrictions preserve source identities and do not make flowering criteria identical.',
            'The warm-domain holdout withheld whole connected groups containing sequences with '
            'first-120-day mean temperature ≥19 °C. Fitting, tuning, normalization and nested '
            'teachers used cooler-source groups only. On 16,742 directly warm records, '
            f'MLP-minus-beta MAE was {_ci(warm_gain)}. This interval includes zero and does '
            'not establish an additional warm-domain benefit or validate future climate responses.',
            'Fig. S5 compares beta + MLP with beta under seven post-fit evaluation policies: equal '
            'record, source, weather-cell and represented-zone weights; common source strata; and separate '
            'DWD and C2D2 record means. These contrasts retain saved predictions. Common strata changes '
            'both support and weighting, so this restriction cannot isolate weighting alone. The policies '
            'are evaluation sensitivities and do not refit the models.',
            'Calibration controls expand beta curvature down to 0.03125 under matched 320- and '
            '1,280-update budgets and include a temperature-free calendar comparator. All '
            'settings are selected using calibration groups alone. Historical controls and '
            'exploratory future sensitivities preserve the original fitted models and are '
            'separate from primary three-model and beta-pair ensemble estimates.']],
        ['S5. Future exposure depends on threshold and ensemble membership', [
            'Both future ensembles retain the same 4,030 locations across years, GCMs, periods '
            'and thresholds. The primary ensemble contains linear thermal, beta thermal and '
            'beta + MLP; the sensitivity contains beta and beta + MLP. Sowing, fitted '
            'parameters and reference climate remain fixed. Period means use the same GCM '
            'product and average years independently. Exposure requires resolved flowering '
            'and milk rather than maturity; missing windows never receive zero exposure.',
            f'At ≥30 °C under SSP5-8.5, the primary phenology and climate shares are '
            f'{_share(c3, "phenology")} and {_share(c3, "gcm")}, with ensemble SD '
            f'{_number(c3.ensemble_sd_d)} d. Removing linear on identical locations gives '
            f'{_share(c2, "phenology")} and {_share(c2, "gcm")}, with SD '
            f'{_number(c2.ensemble_sd_d)} d. Fig. S6 compares both memberships across '
            'thresholds and pathways.',
            f'For the three-model ensemble under SSP5-8.5, the phenology share at ≥25 °C is '
            f'{_share(component(threshold=25), "phenology")}; the climate share at ≥35 °C is '
            f'{_share(component(threshold=35), "gcm")}. Component dominance must therefore '
            'be tied to the tested threshold, pathway and model membership. All regional '
            'matrices and absolute spread values remain in the workbook.',
            'Regional means are formed before exact crossed GCM × phenology accounting. '
            'Climate, phenology and interaction sums of squares add to the total; shares '
            'divide by total SS and ensemble SD is sqrt(total SS / number of combinations). '
            'Component SDs combine in squares. Constant ensembles have zero spread and '
            'undefined shares. The beta model and MLP correction share fitted components; '
            'these are finite-ensemble summaries rather than independent-model ANOVA or '
            'probabilities of total uncertainty (Yip et al., 2011).']],
        ['S6. Essential methods and reproducibility', [
            old_supplement['S6. Essential methods and reproducibility'][0],
            old_supplement['S6. Essential methods and reproducibility'][1],
            'Linear thermal and beta thermal fit seventeen positive ordered thresholds '
            'against the mixed observation loss. MLP corrects beta arrivals using stage and '
            'baseline dates, sowing and reference climate, and weather available up to the '
            'baseline arrival. Three-fold groupwise beta teachers prevent in-sample residual '
            'targets; neural normalization uses calibration groups only. Thermal response '
            'and stage thresholds are fitted jointly, so the linear–beta contrast is not '
            'an isolated physiological response experiment. Settings appear in Table S3; '
            'exact predictors, selected parameters and receipts remain in the code release.',
            old_supplement['S6. Essential methods and reproducibility'][3],
            'The eight equations below preserve their mathematics and editable form. '
            'Supplementary data and code retain record identities, complete crosswalks, '
            'saved predictions, sensitivity results and figure workbooks. Scoped '
            'three-model evidence records the selected families, fixed cohorts, simultaneous '
            'families and future ensemble memberships. Source/output hashes connect '
            'reported values to immutable fitted results. Rebuild with reproduce.py --paper '
            'and check with --verify from the complete repository.']],
    ]
    _scope_equation_definitions(article)
    _scope_equation_definitions(supplement)
    definitions = supplement['publication_equation_definitions']
    supplement['sections'].append(['Supplementary equations', [definitions[f'S{i}'] for i in range(1, 9)]])
    supplement['equation_key'] = ' '.join(definitions[f'S{i}'] for i in range(1, 9))
    table = next(t for t in supplement['tables'] if t['caption'].startswith('Table S3.'))
    table['caption'] = 'Table S3. Settings for the three selected model families. Selection uses calibration groups exclusively.'
    table['headers'] = ['Model family', 'Structure and calibration settings']
    table['rows'] = [
        ['Linear thermal (T)',
         'Triangular response with base/optimum/maximum 8/30/44 °C; seventeen positive ordered thresholds; '
         'Adam 0.008, gradient norm cap 5; 80, 160 or 320 updates. Zero-update initialization is diagnostic only.'],
        ['Beta thermal (nonlinear_T)',
         'Yin beta response at the same cardinal temperatures; curvature candidates 0.25, 0.5, 1, 2 and 4; '
         'seventeen positive ordered thresholds; same thermal optimizer and candidate budgets.'],
        ['Beta + MLP (residual_MLP)',
         'Additive correction to calibrated beta dates; three-fold groupwise beta teachers; '
         '48/32 hidden units, GELU, AdamW 0.003, weight decay 0.001; '
         'candidate updates 0, 80, 160, 320 with extensions 640, 1280 and 2560.'],
    ]
    table['caption'] += (' All families retain λ = 0.25 and date-loss divisor 10 d. '
        'Assessment scale starts at 2 d, is restricted to 0.5–15 d and uses Adam 0.025 '
        'for 20–80 calibration-only iterations. Expanded-curvature and calendar controls '
        'are sensitivity experiments described in Section S4.')
    table['column_widths_cm'] = [4.2, 11.8]
    for content in (article, supplement):
        content['model_family_count'] = 3
        content['published_families'] = list(FAMILIES)
        if 'publication_model_selection' in content:
            content['publication_model_selection']['published_families'] = list(FAMILIES)
        for key in ('site_accuracy_evidence', 'europe_exposure_evidence'):
            if key in content:
                content[key]['families'] = list(FAMILIES)
        if 'europe_exposure_evidence' in content:
            content['europe_exposure_evidence']['estimand'] = (
                'Fractional Tmax ≥30 °C days during simulated flowering-proxy-to-milk windows; '
                'identical three-model sequences, averaged within observation location then equally across locations')
        content['three_model_content'] = dict(
            primary_families=list(FAMILIES), beta_family_pair=list(BETA_PAIR),
            historical_sequences=52669, historical_locations=4521,
            future_common_locations=4030, regional_effect_family=60,
            regional_interaction_family=54,
            evidence_folder=str(OUT.relative_to(EVIDENCE)))
    if supplement['publication_equation_latex'] != equations:
        raise ValueError('Three-model content must not modify the eight equation formulae')
    _check_prose(article, supplement)
    return article, supplement
