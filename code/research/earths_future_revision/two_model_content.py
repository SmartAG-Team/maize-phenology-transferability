"""Author-selected linear versus residual ML manuscript, backed by scoped evidence.

This final content transform accepts the current manuscript dictionaries and
returns copies. It never refits models, edits fitted evidence or writes papers.
Numerical statements require the verified, freshly selected two-model tables;
the previous comparison cannot silently supply missing estimates or cohorts.
"""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import json
import re

import numpy as np
import pandas as pd

from .two_model_config import CLIMATE, FAMILIES, HIST, OUT, ROOT, ZONES
from .two_model_weather import WEATHER
from .two_model_cold_diagnostics import OUT as COLD
from .yield_sensitivity import LOSS_PER_DEGREE_DAY, OUTPUT as YIELD, SOURCE_DOI, verify_outputs


TITLE = 'Residual learning reduces error in a recorded-window hot-day indicator for European maize'
PROTOCOLS = ('random', 'spatial', 'temporal_2011')
REVIEW_ARCHIVE = 'maize_phenology_earths_future_review_20261120.zip'
YIELD_REFERENCE = (
    'Butler, E. E., & Huybers, P. (2015). Variations in the sensitivity of US maize yield to extreme '
    'temperatures by region and growth phase. Environmental Research Letters, 10(3), 034009. '
    f'https://doi.org/{SOURCE_DOI}')
CORRESPONDING_ORCID = 'https://orcid.org/0009-0003-0619-5849'
RELEASE_REFERENCE = (
    'Yao, L., Chen, B., Wu, D., He, L., Srivastava, A. K., Li, L., & Zhao, G. (2026). '
    'European maize phenology and hot-day exposure reproducibility package (Version 2026-11-20) '
    '[Data set and software]. Confidential review archive. ' + REVIEW_ARCHIVE)


def _read(folder, name):
    return pd.read_csv(_verified_path(folder, f'{name}.csv'))


def _verified_path(folder, filename):
    path = folder / filename
    if not path.is_file():
        raise FileNotFoundError(f'Two-model manuscript requires {path}')
    proof_path = folder / 'verification.json'
    proof = json.loads(proof_path.read_text())
    hashes = proof.get('output_sha256', {})
    expected = hashes.get(path.name, hashes.get(str(path)))
    if not proof.get('complete') or expected != sha256(path.read_bytes()).hexdigest():
        raise ValueError(f'Two-model manuscript requires verified evidence: {path}')
    return path


def recorded_window_visit_counts():
    """Count assessment-bounded reference windows on the scored pooled cohort."""
    keys = ['protocol', 'u']
    windows = pd.read_csv(_verified_path(HIST, 'window_predictions.csv.gz'),
        usecols=keys + ['observed_start', 'observed_end', 'threshold_c'])
    windows = windows[windows.threshold_c.eq(30)]
    records = pd.read_csv(_verified_path(HIST, 'day_predictions.csv.gz'),
        usecols=keys + ['stage', 'elapsed_days', 'observation_role', 'monotonic_adjusted'])
    roles = []
    for stage, boundary in [('R1', 'observed_start'), ('R3', 'observed_end')]:
        role = f'{stage}_role'
        matched = records.loc[records.stage.eq(stage) & ~records.monotonic_adjusted,
            keys + ['elapsed_days', 'observation_role']].rename(
                columns={'elapsed_days': boundary, 'observation_role': role})
        windows = windows.merge(matched, on=keys + [boundary], how='left', validate='one_to_one')
        roles.append(role)
    if not windows[roles].isin(['stage_at_visit', 'stage_onset_date']).all(axis=None):
        raise ValueError('Reference windows require both original observation roles')
    return windows[roles].eq('stage_at_visit').any(axis=1).groupby(windows.protocol).sum().to_dict()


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


def _n(value):
    value = float(value)
    if not np.isfinite(value) or value != int(value) or value < 0:
        raise ValueError('Manuscript counts require nonnegative integers')
    return f'{int(value):,}'


def _v(value, decimals=2, *, signed=False):
    value = float(value)
    if not np.isfinite(value):
        raise ValueError('A manuscript estimate must be finite')
    return (f'{value:+.{decimals}f}' if signed else f'{value:.{decimals}f}').replace('-', '−')


def _interval(row, *, simultaneous=False):
    prefix = 'simultaneous_' if simultaneous else ''
    low, high = float(row[prefix + 'low']), float(row[prefix + 'high'])
    if not low <= float(row.value) <= high:
        raise ValueError('Evidence interval does not contain its estimate')
    return f'{_v(low)}–{_v(high)}'


def _families(frame):
    if set(frame.family) != set(FAMILIES):
        raise ValueError('Two-model manuscript found unexpected model families')


def _load():
    names = ('phenology_scores', 'phenology_gains', 'phenology_support',
             'exposure_scores', 'exposure_gains', 'location_errors',
             'regional_gains', 'evaluation_weight_gains', 'attribution_summary', 'attribution_support',
             'historical_regional_means')
    historical = {name: _read(HIST, name) for name in names}
    historical.update({name: _read(WEATHER, name)
                       for name in ('weather_scores', 'weather_contrasts', 'temperature_cutoffs')})
    for name in ('evaluation_weight_gains', 'weather_scores', 'weather_contrasts'):
        if not historical[name].source.eq('all').all():
            raise ValueError('Publication evaluation requires the combined observation cohort')
    historical['temperature_pulse_summary'] = _read(COLD, 'temperature_pulse_summary')
    climate = _read(CLIMATE, 'regional_ensemble_responses')
    for name in ('phenology_scores', 'exposure_scores', 'historical_regional_means'):
        _families(historical[name])
    _families(climate)
    gains = historical['exposure_gains']
    primary = _where(gains, threshold_c=30, metric='gain_days')
    if 'outcome' in primary:
        primary = _where(primary, outcome='exposure')
    primary = primary[primary.protocol.isin(('spatial', 'temporal_2011'))]
    if 'en_zone' in primary:
        primary = _where(primary, en_zone='all')
    if len(primary) != 2 or not primary.family_size.eq(2).all():
        raise ValueError('Primary exposure inference requires the two-comparison family')
    regional = _where(historical['regional_gains'], threshold_c=30, metric='gain_days')
    if len(regional) != 20 or not regional.family_size.eq(10).all():
        raise ValueError('Regional inference requires ten-region families')
    for protocol in PROTOCOLS:
        score = _where(historical['phenology_scores'], protocol=protocol, metric='mae_days')
        if len(score) != 2:
            raise ValueError('Each phenology design requires two paired model estimates')
    for scenario in ('ssp245', 'ssp585'):
        q = _where(climate, scenario=scenario, threshold_c=30, en_zone='all')
        if len(q) != 2 or q.sites.nunique() != 1:
            raise ValueError('Future comparisons require the same two-model locations')
    for protocol in ('spatial', 'temporal_2011'):
        q = _where(historical['attribution_summary'], protocol=protocol, threshold_c=30, en_zone='all')
        values = q.set_index('metric').value
        if not np.isclose(values['timing'] + values['duration'], values['total'], rtol=0, atol=1e-10):
            raise ValueError('Attribution components must equal the identical-cohort total gain')
    return historical, climate


def _equations(supplement):
    """Replace every visible equation and its definition as one consistent set."""
    old = supplement.get('publication_equation_latex', {})
    definitions = deepcopy(supplement.get('publication_equation_definitions', {}))
    equations = {k: deepcopy(old[k]) for k in ('S1', 'S5', 'S6', 'S7') if k in old}
    # These formulas are self-contained so the transform can also accept content
    # before the earlier editorial transforms have populated equation overrides.
    equations.setdefault('S1', [r'\mathrm{MAT}=\frac{1}{30}\sum_{a=1981}^{2010}\frac{1}{N_a}\sum_{q=1}^{N_a}\frac{T_{\min,a,q}+T_{\max,a,q}}{2}'])
    equations['S2'] = [
        r'r(T)=T-8\quad(8\leq T\leq30),\qquad r(T)=\frac{22(44-T)}{14}\quad(30<T<44)',
        r'r(T)=0\quad\mathrm{otherwise},\qquad C(d)=\sum_{q=0}^{d}r(T_q),\quad C(-1)=0',
        r'd_h=\min\{d\in\{0,\ldots,H-1\}:C(d)\geq\theta_h\}',
        r'\hat t_h^{T}=\max\left[0,d_h-1+\frac{\theta_h-C(d_h-1)}{\max[C(d_h)-C(d_h-1),\epsilon_r]}\right]',
        r'\hat t_h^{\mathrm{fit}}=\hat t_h^{T}\quad(\mathrm{crossing\ found})',
        r'\hat t_h^{\mathrm{fit}}=H-1+\frac{\theta_h-C(H-1)}{\max[C(H-1)/H,\epsilon_{\mathrm{tail}}]}\quad(\mathrm{otherwise})']
    equations['S3'] = [
        r'z_{i,h}=(x_{i,h}-\mu)/\sigma_x,\qquad\delta_{i,h}=f_\psi(z_{i,h})',
        r'\hat t^{M}_{i,h}=\max_{1\leq g\leq h}\max[0,\hat t^{T}_{i,g}+\delta_{i,g}]']
    equations['S4'] = [
        r'\mathcal{L}=\frac{1}{10\ \mathrm{days}}\sum_iw_i|\hat t_{i,h_i}-t_i|',
        r'\qquad-\lambda\sum_jv_j\log\max\left[\sum_{k=\ell_j}^{u_j}p_k(d_j),\varepsilon\right]+\mathcal{R}']
    equations.setdefault('S5', [
        r'\tau_h=\max_{1\leq g\leq h}\hat t_g,\quad a_h(d)=\sigma\left(\frac{d-\tau_h}{s_{\mathrm{day}}}\right)',
        r'\widetilde p_0=1-a_1,\quad\widetilde p_k=a_k-a_{k+1}\ (1\leq k<17),\quad\widetilde p_{17}=a_{17}',
        r'p_k(d)=\frac{\max[\widetilde p_k(d),\varepsilon]}{\sum_{b=0}^{17}\max[\widetilde p_b(d),\varepsilon]}'])
    equations.setdefault('S6', [
        r'w_i=\frac{1}{K_D S_{D,h_i}Y_{D,\ell_i,h_i}N_{D,\ell_i,a_i,h_i}},\quad\sum_iw_i=1',
        r'v_j=\frac{1}{K_V S_{V,c_j}Y_{V,\ell_j,c_j}N_{V,\ell_j,a_j,c_j}},\quad\sum_jv_j=1'])
    equations.setdefault('S7', [r'\hat u_i=\min[\max(d_i,\hat t_{i,h_i}),U_i],\quad e_i=\hat u_i-d_i'])
    equations['S8'] = [
        r'L(s,d)=|E_\tau(s,s+d)-E_{\mathrm{recorded}}|',
        r'A_s=\frac{[L(s_0,d_0)-L(s_1,d_0)]+[L(s_0,d_1)-L(s_1,d_1)]}{2}',
        r'A_d=\frac{[L(s_0,d_0)-L(s_0,d_1)]+[L(s_1,d_0)-L(s_1,d_1)]}{2}',
        r'A_s+A_d=L(s_0,d_0)-L(s_1,d_1)']
    definitions.update({
        'S1': 'Here, MAT is 1981–2010 reference mean annual temperature (°C). Index a runs over 30 years, q over the Nₐ calendar days in year a, and Tmin and Tmax are daily air temperatures (°C) at the reference weather cell. Days receive equal weight within each annual mean.',
        'S2': 'Here, T is daily mean air temperature (°C), and r(T) is the linear thermal increment (°C d). Fixed base, optimum and maximum temperatures are 8, 30 and 44 °C. The peak increment is 22 °C d. These are model constants. C(d) is cumulative thermal time through day d after sowing. For h = 1, …, 17, θₕ is the fitted ordered stage threshold, dₕ its first crossing and t̂ᵀₕ its interpolated arrival (d). H is the weather horizon; εᵣ = 0.01 °C d and εtail = 0.1 equivalent °C d per day. A missing crossing remains unavailable in evaluation. The finite tail extension is used only to evaluate calibration loss.',
        'S3': 'Here, T and M denote the frozen linear model and residual ML, respectively. The feature vector xᵢ,ₕ contains stage identity, current and preceding linear arrivals, weather summaries through the baseline arrival, sowing predictors and fixed reference climate. Source-calibration means μ and scales σₓ standardize these features. Scales are floored at 0.05. The MLP fψ has 48 and 32 hidden units with GELU activation and predicts an additive correction δ in days. The cumulative maximum enforces nondecreasing nonnegative evaluation arrivals. Unresolved baseline arrivals and dates outside the weather horizon remain unavailable. Training uses excluded-group linear teacher arrivals in place of final-base arrivals and a 0.001 d stage-index offset. Evaluation follows the formula shown. Linear-base parameters remain frozen.',
        'S4': 'Here, ℒ is the dimensionless mixed-observation loss. Dated event i has recorded day tᵢ, output hᵢ and predicted arrival t̂ᵢ,ₕᵢ. Assessment j has recorded day dⱼ and retained category bounds ℓⱼ and uⱼ. Its likelihood sums the corresponding category probabilities from Eq. S5. Exact categories have ℓⱼ = uⱼ. Weights wᵢ and vⱼ are defined in Eq. S6. Here λ = 0.25, the date divisor is 10 d and ε = 10⁻¹⁰. ℛ includes the 0.001 squared log-scale penalty around log(2) and the 0.001 adjacent-arrival reversal term. Neural optimizer weight decay is separate. Calibration-only extensions never replace missing reported arrivals.',
        'S5': 'Here, t̂ₕ is arrival at output h, τₕ its cumulative maximum across g ≤ h, and d an assessment day, all in days after sowing. The logistic function is σ(z) = 1/[1 + exp(−z)]. The fitted assessment scale sday is constrained to 0.5–15 d. Categories 0, 1–16 and 17 represent pre-VE, intermediate outputs and R6. Probabilities are floored at ε = 10⁻¹⁰ and normalized across categories. Nonfinite arrivals use day 10,000, with negative infinity mapped to zero, only inside the likelihood. Evaluation retains missingness. Reporting-statistic flags are retained for audit and do not shift physiological schedules.',
        'S6': 'Here, wᵢ and vⱼ are separately normalized dated-event (D) and assessment (V) calibration weights. K counts represented outputs, S supporting weather locations, Y represented planting years and N eligible records within output, location and year. Indices i and j identify records, hᵢ and cⱼ their categories, ℓ the location and a the planting year. Counts are recomputed within each eligible calibration subset. Reported overall scores use equal records. Window comparisons average sequences within observation location before giving locations equal weight.',
        'S7': 'Here, dᵢ is assessment day, t̂ᵢ,ₕᵢ arrival at its recorded output and Uᵢ the next arrival, all in days after sowing. R6 has Uᵢ = +∞. A missing next arrival is right-censored only for assessments inside the archived 0–366 d horizon. A missing current arrival remains unscored. The closest point ûᵢ in the closed interval gives signed error eᵢ = ûᵢ − dᵢ. Positive errors indicate later simulated development. Compatible assessments and boundary ties score zero without identifying an unobserved onset.',
        'S8': 'Here, s is the flowering-proxy date and d the flowering-to-milk duration (d). Eτ is fractional hot-day overlap from Eq. 3, and Erecorded uses both recorded boundary dates and the same daily weather. A boundary may be a native dated event or a stage-assessment visit. Subscripts 0 and 1 identify linear and corrected windows. L is absolute exposure error (d); positive Aₛ or Aᵈ indicates reduced error from date or duration correction. Their signed sum is the total paired error reduction. All four windows must be positive, finite and inside the same weather horizon. Contributions are computed per sequence, averaged within location and then across locations. They are fixed-weather accounting effects, not physiological causal effects.'})
    ordered = {f'S{i}': equations[f'S{i}'] for i in range(1, 9)}
    definitions = {f'S{i}': definitions[f'S{i}'] for i in range(1, 9)}
    supplement['publication_equation_latex'] = ordered
    supplement['publication_equation_definitions'] = deepcopy(definitions)
    supplement['equation_definitions'] = deepcopy(definitions)
    supplement['diagnostic_equations'] = {'S8': {'definition': definitions['S8'], 'latex': ordered['S8']}}
    # Renderer source IDs are used only as fallbacks; all eight formulas have
    # explicit publication overrides, including the new S3 and S8 mathematics.
    supplement['equation_source_numbers'] = {f'S{i}': f'S{i}' for i in range(1, 9)}
    supplement['equation_key'] = ' '.join(definitions.values())
    return definitions


def _check_prose(article, supplement):
    if len(article['abstract'].split()) >= 250:
        raise ValueError('Abstract must be shorter than 250 words')
    if len(article['plain_language_summary'].split()) > 200:
        raise ValueError('Plain Language Summary exceeds 200 words')
    if len(article['key_points']) != 3 or any(len(x) > 140 for x in article['key_points']):
        raise ValueError('Three key points of at most 140 characters are required')
    result_sections = [(h, p) for h, p in article['sections'] if re.match(r'3\.[1-5]\. ', h)]
    if len(result_sections) != 5:
        raise ValueError('The approved Results require five subsections')
    words = sum(len(p.split()) for _, paragraphs in result_sections for p in paragraphs)
    if not 950 <= words <= 1100:
        raise ValueError(f'Approved Results length is 950–1,100 words; found {words}')
    if article['figure_stems'] != [f'fig{i}' for i in range(1, 8)]:
        raise ValueError('Seven main figures are required')
    if supplement['figure_stems'] != [f'figs{i}' for i in range(1, 6)]:
        raise ValueError('Five supplementary figures are required')
    visible = json.dumps([[d.get(k) for k in ('title', 'abstract', 'key_points',
        'plain_language_summary', 'sections', 'tables', 'equation_key',
        'equation_definitions', 'publication_equation_latex')] for d in (article, supplement)], ensure_ascii=False)
    if re.search(r'\b(?:beta|RF|Transformer|nonlinear_T|residual_MLP|residual_RF|thermal_transformer)\b|three.model|four.model|five.model|52\.4%', visible, re.I):
        raise ValueError('Retired comparison remains in active manuscript content')
    for field in ('publication_equation_latex', 'publication_equation_definitions', 'equation_source_numbers'):
        if set(supplement[field]) != {f'S{i}' for i in range(1, 9)}:
            raise ValueError('All eight supplementary equations require consistent overrides')
    return words


def integrate(article, supplement):
    """Return the complete two-model scientific text on verified paired cohorts."""
    article, supplement = deepcopy(article), deepcopy(supplement)
    historical, climate = _load()
    phenology = historical['phenology_scores']
    phenology_gains = historical['phenology_gains']
    scores = historical['exposure_scores']
    gains = historical['exposure_gains']
    regional = historical['historical_regional_means']
    attribution = historical['attribution_summary']

    def phen(protocol, family):
        return _one(phenology, protocol=protocol, family=family, metric='mae_days')

    def phengain(protocol):
        return _one(phenology_gains, protocol=protocol, metric='gain_percent')

    def heat(protocol, family, threshold=30):
        criteria = dict(protocol=protocol, family=family, metric='mae_days', threshold_c=threshold)
        if 'outcome' in scores:
            criteria['outcome'] = 'exposure'
        if 'en_zone' in scores:
            criteria['en_zone'] = 'all'
        return _one(scores, **criteria)

    def heatgain(protocol, threshold=30, metric='gain_days'):
        criteria = dict(protocol=protocol, threshold_c=threshold, metric=metric)
        if 'outcome' in gains:
            criteria['outcome'] = 'exposure'
        if 'en_zone' in gains:
            criteria['en_zone'] = 'all'
        return _one(gains, **criteria)

    def hist(zone, family):
        return _one(regional, en_zone=zone, family=family)

    def attr(protocol, metric, zone='all'):
        return _one(attribution, protocol=protocol, threshold_c=30, en_zone=zone, metric=metric)

    def future(scenario, family, zone='all', threshold=30):
        return _one(climate, scenario=scenario, family=family, en_zone=zone, threshold_c=threshold)

    def weather(protocol, condition, outcome='exposure'):
        return _one(historical['weather_scores'], protocol=protocol, condition=condition,
                    outcome=outcome, source='all', window_days=120)

    warm_sp, warm_te = weather('spatial', 2), weather('temporal_2011', 2)
    cool_sp, cool_te = weather('spatial', 0), weather('temporal_2011', 0)
    contrast_sp = _one(historical['weather_contrasts'], protocol='spatial',
                      outcome='exposure', source='all', window_days=120)
    contrast_te = _one(historical['weather_contrasts'], protocol='temporal_2011',
                      outcome='exposure', source='all', window_days=120)
    atlantic_gain = _one(historical['regional_gains'], protocol='spatial',
                        en_zone='ATN', threshold_c=30, metric='gain_days')
    pannonian_gain = _one(historical['regional_gains'], protocol='spatial',
                         en_zone='PAN', threshold_c=30, metric='gain_days')
    spatial_gain, later_gain = heatgain('spatial'), heatgain('temporal_2011')
    spatial_pct = heatgain('spatial', metric='gain_percent')
    later_pct = heatgain('temporal_2011', metric='gain_percent')
    ht, hm = hist('all', 'T'), hist('all', 'linear_MLP')
    ms0, ms1 = hist('MDS', 'T'), hist('MDS', 'linear_MLP')
    al0, al1 = hist('ALS', 'T'), hist('ALS', 'linear_MLP')
    at0, at1 = hist('ATC', 'T'), hist('ATC', 'linear_MLP')
    f50, f51 = future('ssp585', 'T'), future('ssp585', 'linear_MLP')
    f20, f21 = future('ssp245', 'T'), future('ssp245', 'linear_MLP')
    climate_sites = _read(CLIMATE, 'site_support')
    retained = climate_sites[climate_sites.used_pair]
    forcing_cells = retained.gddp_cell.nunique()
    climate_support = _read(CLIMATE, 'regional_support').set_index('en_zone')
    climate_gcms = _read(CLIMATE, 'regional_gcm_responses')
    paired_change = _where(climate_gcms, scenario='ssp585', en_zone='all', threshold_c=30).pivot(
        index='gcm', columns='family', values='change_d')
    change_effect = paired_change['linear_MLP'] - paired_change['T']
    visits = recorded_window_visit_counts()
    yield_proof = verify_outputs()
    yield_means = pd.read_csv(YIELD / 'ensemble_results.csv').query("zone == 'all'")
    yield_effects = pd.read_csv(YIELD / 'paired_effects.csv').query("zone == 'all'")
    yield_base = _one(yield_means, scenario='ssp585', support='published', family='T')
    yield_residual = _one(yield_means, scenario='ssp585', support='published', family='linear_MLP')

    # Location fractions use the same location-level paired loss as the MAE;
    # zero exposure and exact ties are retained as observations, not missingness.
    def fractions(protocol):
        q = _where(historical['location_errors'], protocol=protocol, threshold_c=30)
        if 'outcome' in q:
            q = _where(q, outcome='exposure')
        column = next((k for k in ('gain_days', 'gain', 'exposure_gain_days') if k in q), None)
        if column is None:
            raise ValueError('Location evidence must provide the paired exposure gain')
        values = q[column].to_numpy(float)
        if not len(values) or not np.isfinite(values).all():
            raise ValueError('Location gain fractions require finite paired support')
        return tuple(_v(100 * np.mean(mask), 1) for mask in (values > 0, values < 0, values == 0))

    sp_fraction, te_fraction = fractions('spatial'), fractions('temporal_2011')
    support_rows = [_one(historical['attribution_support'], protocol=protocol,
        threshold_c=30, en_zone='all') for protocol in ('spatial', 'temporal_2011')]
    if all(int(row.excluded_sequences) == 0 for row in support_rows):
        support_sentence = ('All scored reference windows met the counterfactual eligibility rules, '
            'so attribution retained the primary validation cohorts without exclusions.')
    else:
        support_sentence = (f'Counterfactual eligibility retained {_n(support_rows[0].eligible_sequences)} '
            f'spatial and {_n(support_rows[1].eligible_sequences)} later-year windows; '
            'each attribution total was recomputed on that exact cohort.')
    south_sp, south_te = attr('spatial', 'total', 'MDS'), attr('temporal_2011', 'total', 'MDS')
    south_contrasts = [attr(protocol, 'duration_minus_timing', 'MDS')
        for protocol in ('spatial', 'temporal_2011')]
    south_sentence = (f'Mediterranean South retained {_n(south_sp.sequences)} spatial '
        f'and {_n(south_te.sequences)} later-year recorded windows.')
    if all(float(row.low) <= 0 <= float(row.high) for row in south_contrasts):
        south_sentence += ' Its component-difference intervals included zero, so pooled date dominance did not establish regional dominance.'
    attribution_sentence = []
    for protocol, label in (('spatial', 'Spatial'), ('temporal_2011', 'Later-year')):
        timing, duration, total, contrast = (attr(protocol, k) for k in
            ('timing', 'duration', 'total', 'duration_minus_timing'))
        if float(contrast.low) > 0:
            interpretation = 'duration contributed more'
        elif float(contrast.high) < 0:
            interpretation = 'date correction contributed more'
        else:
            interpretation = 'the component-difference interval included zero'
        attribution_sentence.append(
            f'{label} mean date and duration contributions were {_v(timing.value, signed=True)} '
            f'and {_v(duration.value, signed=True)} d, summing to {_v(total.value)} d. '
            f'{interpretation} (duration-minus-date difference {_v(contrast.value, signed=True)} d, '
            f'95% interval {_v(contrast.low, signed=True)} to {_v(contrast.high, signed=True)} d).')

    key_points = [
        'Residual correction reduced held-out error in the recorded-window hot-day indicator by about one quarter.',
        'The reduction in recorded-window indicator error was largest in warmer seasons and varied across regions.',
        'Phenology correction increased projected mid-century hot-day overlap under both climate pathways.']
    abstract = (
        'Climate-impact assessments count hot days during sensitive crop stages, making the indicator dependent on simulated crop calendars. '
        'We used 220,281 maize phenology observations from 22 European countries to evaluate a multilayer perceptron correction of a frozen linear thermal-time model. '
        'We quantified a recorded-window hot-day indicator as the cumulative overlap, in days, between the flowering-proxy-to-milk window and calendar days with maximum air temperature ≥30 °C. The reference used native event dates or stage-assessment visit dates. '
        f'In buffered spatial validation, mean absolute error declined from {_v(heat("spatial", "T").value)} to '
        f'{_v(heat("spatial", "linear_MLP").value)} days. In later-year validation it declined from '
        f'{_v(heat("temporal_2011", "T").value)} to {_v(heat("temporal_2011", "linear_MLP").value)} days. '
        'The largest absolute gains occurred in warmer seasons, with substantial regional variation. '
        'Shifts in the start date contributed more to the pooled improvement than changes in duration. '
        'In a fixed-sowing experiment with five climate models, the projected 2041–2060 increase from 1995–2014 '
        f'under the high-emissions Shared Socioeconomic Pathway (SSP5–8.5) rose from {_v(f50.change_d)} to {_v(f51.change_d)} days with the correction. '
        f'The paired increase attributable to the correction averaged {_v(change_effect.mean())} days '
        f'({_v(change_effect.min())}–{_v(change_effect.max())} days across the five climate models). '
        'Phenology model choice changes projected hot-day overlap during early reproductive development even under identical climate forcing and sowing dates.')
    plain = (
        'The timing of maize flowering and the milk stage affect how many hot days overlap early grain development. '
        'We tested a machine-learning correction to a temperature-based model using European crop records. '
        'The correction reduced the average error in estimated hot-day overlap by about one quarter in tests at held-out locations and in later years. '
        'With the same sowing dates in past and future climate simulations, the correction increased the projected rise in hot days under both climate pathways. '
        'The experiments show how crop calendars affect the estimated exposure. Future predictive accuracy and the effects on crop damage and yield remain open questions.')

    intro = [
        'Heat exposure during maize development depends on both the weather and the dates over which exposure is counted. Flowering and early grain development are relevant to heat sensitivity, but a hot day can influence a window-based exposure indicator only when it overlaps that window (Lizaso et al., 2018). Crop-calendar shifts can therefore change projected exposure even under identical weather (Minoli et al., 2022). Reliable applications require attention to predicted developmental boundaries as well as to temperature forcing.',
        'Linear thermal models translate daily temperature into accumulated development and successive stage arrivals (Jones et al., 2017) and (Kumudini et al., 2014). Their transparent structure supports regional applications, yet shared parameters can leave systematic errors across environments and observation sources. A learned residual correction can represent patterns remaining in process-model predictions while retaining their calibrated foundation (Reichstein et al., 2019) and (Ou et al., 2025). Independent evaluation is needed to establish whether that extra flexibility transfers to locations and years excluded from fitting (Wallach et al., 2021).',
        'The specific unresolved question is whether correcting the same linear model improves the recorded-window indicator subsequently calculated from its stage dates. A lower pooled phenology error cannot establish this by itself. Moving flowering changes the position of the exposure window, while moving milk relative to flowering changes its duration. Those corrections can reinforce or cancel under the same daily weather, and their exposure effect depends on the placement of individual hot spells. Exposure assessment therefore requires validating the predicted window against recorded endpoints.',
        'Historical validation and future application answer separate questions. Recorded endpoints permit direct comparison of model-derived and recorded-window hot-day overlap. Climate simulations instead reveal the consequences of applying the correction under changed forcing. More frequent supra-optimal temperatures can challenge empirical transfer (Wang et al., 2015), and historical skill does not establish the correctness of unobserved future responses. Neither form of hot-day overlap directly measures crop injury or yield.',
        'We therefore compared a calibrated linear thermal-time model with a multilayer perceptron (MLP) correction of its predicted stage dates. We asked whether the correction improves held-out phenology, reduces recorded flowering-proxy-to-milk exposure error, and produces regional gains through date or duration changes. We then quantified its consequences for historical exposure and mid-century projections under two climate pathways. All comparisons use pair-specific common support, retain native endpoint definitions and distinguish equal-record prediction scores from equal-location exposure summaries (Fig. 1).']

    methods = [
        ['2. Materials and methods', []],
        ['2.1. Overall workflow', [
            'We compared a linear thermal-time model with a model that adds multilayer perceptron (MLP) residual corrections to its predicted stage dates. The corrected model is hereafter termed residual ML. We evaluated phenology predictions using grouped random, buffered spatial and later-year validation. The spatial and later-year tests also assessed heat-exposure accuracy. We then estimated historical and future exposure with both models (Fig. 1).']],
        ['2.2. Phenological observations and stage conversion', [
            'The combined modelling cohort contains 220,281 observations from 22 European countries. It includes 191,941 dated events from Deutscher Wetterdienst (DWD), 1981–2025, and 28,340 Crop Development Database (C2D2) assessments, 2002–2021 (Deutscher Wetterdienst, n.d.) and (Hughes et al., 2023, Fig. 2). A dated event constrains its recorded criterion, and an assessment constrains occupancy on its recorded date.',
            'Figure 2 describes the 231,954-record quality-controlled source inventory before model qualification. Of these, 10,387 lacked coordinates, 545 lacked sowing dates, 447 exceeded 366 d after sowing, 115 preceded sowing and 179 lacked required weather, leaving 220,281 records for modelling.',
            'Seventeen ordered outputs carry the harmonized labels VE, V1–V9, VT and R1–R6 (ARVALIS, 2014) and (Licht, 2026). These labels index outputs rather than establish identical biological events. BBCH 61 records male-flowering onset, not female silking. BBCH 53 records tassel-tip visibility. Leaf and stem-node criteria do not establish exact leaf-collar counts. Native definitions govern interpretation (Table S1).',
            'Assessment records retain the reported maximum stage when available and documented mean or major-stage fallbacks otherwise. Chronological cumulative maxima and earliest-record retention preserve original identities. No retained record was promoted above its original harmonized category. Reporting-statistic flags and 58 provider-nonstandard codes remain traceable. Coordinates, sowing dates and complete weather are required, with sowing restricted to March–July. A source-calendar audit excluded nine contradictory R5 assessments and five linked vegetative assessments before scoring. Retained sequences keep their original split memberships.']],
        ['2.3. Weather and environmental zones', [
            'Historical hindcasts use daily minimum and maximum temperatures from the containing 0.1° ERA5-Land grid cell (Muñoz-Sabater et al., 2021). Each sequence supplies 367 d from sowing, astronomical daylength, sowing predictors and fixed 1981–2010 reference climate (Eq. S1). Published EnS v8 Environmental Zones define regional groups. Grid-cell centres outside polygons use the nearest zone (Metzger, 2018). See Table S2.']],
        ['2.4. Linear thermal model and residual ML', [
            'The linear thermal model uses a triangular daily-mean-temperature response with fixed base, optimum and maximum temperatures of 8, 30 and 44 °C. Seventeen positive ordered thermal thresholds are initialized from DWD thermal-time medians and jointly calibrated. Interpolation at the first threshold crossing supplies stage arrivals; unresolved endpoints remain unavailable in evaluation (Eq. S2).',
            'The residual ML model uses an MLP to predict additive corrections to linear arrivals using stage identity, current and preceding baseline dates, sowing and reference-climate predictors, cumulative thermal time, and means and standard deviations of temperature and daylength through the baseline arrival, including trailing 7 and 30 d summaries. Two hidden layers contain 48 and 32 GELU units. Nonnegative cumulative maxima enforce nondecreasing evaluation arrivals, permitting ties (Eq. S3). No observed target stage is a predictor; no weather after the baseline feature endpoint enters these summaries. The calibrated linear-model parameters are held fixed during residual training.']],
        ['2.5. Joint calibration and model selection', [
            'Both models use a mixed objective: hierarchically weighted dated-event mean absolute error (MAE) divided by 10 d plus assessment negative log likelihood weighted by 0.25 (Eqs. S4–S6). An independent 20% of eligible calibration groups selects settings and optimization duration before final source-data fitting. Test observations are excluded from fitting, feature normalization, teacher generation and selection.',
            'Three-fold excluded-group linear teachers provide residual-training features and baseline dates. Every held teacher group is excluded from that teacher’s calibration and nested selection. Inner teachers use fitting groups alone, while final teachers use the eligible source groups after selection. Standardization uses only the corresponding source-calibration features. The correction uses AdamW with learning rate 0.003, weight decay 0.001 and gradient norm cap 5. Candidate updates begin at 0, 80, 160 and 320. A boundary-selected run can extend to 640, 1,280 and 2,560. Seeds are 17 plus outer-fold index. Selection first minimizes unavailable tuning predictions, then mixed loss (Table S3).']],
        ['2.6. Validation designs', [
            'Grouped random validation holds complete weather-cell planting years and connected trial groups together in five folds. Spatial validation withholds 50-km blocks in five folds and excludes calibration cells within 25 km of targets. Later-year validation uses planting years before 2011 for calibration and from 2011 onward for testing. Calibration labels and forcing also end before 1 January 2011 (Table 1).',
            'Post-fit temperature diagnostics group seasons by mean daily temperature over the first 120 d after sowing. Terciles of distinct weather-cell/sowing-date combinations in spatial validation define common cutoffs for both models and validation designs. Ninety- and 150-day windows assess sensitivity. Weather-group exposure errors average sequences within location and group before equal-location aggregation. Shared weather-cell draws provide subgroup and warmest-minus-coolest contrasts (Table S4). These comparisons describe weather-associated variation rather than a controlled temperature response.',
            'All stages and linked sequences remain within their assigned sampling group. Calibration sizes, periods and environmental support differ among designs, so between-design differences do not isolate warming (Roberts et al., 2017) and (Ploton et al., 2020). Each comparison independently selects records with finite predictions from the two reported models. No other model defines eligibility.']],
        ['2.7. Performance indicators and inference', [
            'MAE is the primary performance indicator. Signed bias describes error direction in days (Eqs. 1–2, Willmott et al., 1985, Fox, 1981). Dated-event error is predicted arrival minus recorded day. Assessment error is signed distance from the visit day to its simulated occupancy interval, with compatible visits scoring zero (Eq. S7). This native score does not identify an unobserved onset.',
            'Overall phenology scores weight records equally. Window errors first average sequences within observation location and then give locations equal weight. Neither estimand is weighted by European crop area. Paired whole-weather-cell resampling retains repeated years and stages and uses 4,000 shared draws for model differences. Primary ≥30 °C exposure-error gains form a defined family of two comparisons, spatial and later-year. Bonferroni-adjusted 97.5% individual intervals provide nominal 95% family coverage. Regional gain inference uses ten-region families separately within each design, with 99.5% individual intervals. Pointwise 95% intervals are reported separately. Evaluation-weight and neighboring-cell block sensitivities accompany the primary estimates (Fig. S1). Intervals condition on saved fits and observed composition. They exclude refitting and training-seed variability.']],
        ['2.8. Recorded-window validation and historical exposure', [
            'Exposure integrates fractional days with daily Tmax ≥30 °C between flowering-proxy (R1-labelled) and milk (R3-labelled) endpoints (Eq. 3). Thresholds of 25 and 35 °C assess sensitivity. This is a daily hot-day exposure indicator. Fractional weights describe overlap between the developmental window and calendar days; they do not measure hours above the temperature threshold. The same operator and weather give exposure for the recorded-window reference.',
            f'The reference uses the retained R1- and R3-labelled dates within each planting sequence. For dated events, these are the recorded dates of the native criteria. For assessments, these are visit dates that establish stage occupancy. The paired samples include {_n(visits["spatial"])} visit-bounded windows in spatial validation and {_n(visits["temporal_2011"])} in later-year validation. We interpret the pooled score as agreement with this combined reference indicator. For visit-bounded windows, transition timing remains uncertain.',
            'Positive gain is linear absolute exposure error minus corrected absolute error. Symmetric fixed-weather accounting partitions that gain into date and duration contributions by averaging the two orders of changing window position and length (Eq. S8). Every actual and swapped window must be positive, finite and within the weather horizon; boundaries are never clipped and missing exposure is never imputed. The attribution uses the same recorded-window reference, including visit dates where applicable, and reports its own support and paired component difference. Historical applications use the broader common-prediction cohort, averaging sequences within location before regional summaries.']],
        ['2.9. Future exposure application', [
            'Five global climate models (GCMs) from NASA NEX-GDDP-CMIP6 drive the 1995–2014 baseline and 2041–2060 future simulations under Shared Socioeconomic Pathways (SSPs) SSP2–4.5 and SSP5–8.5 (Thrasher et al., 2022): ACCESS-CM2, CNRM-CM6-1, IPSL-CM6A-LR, MIROC6 and MPI-ESM1-2-HR. Each 0.1° ERA5-Land cell uses its rounded median observed sowing day and daily temperatures from the containing 0.25° climate-forcing cell. Sowing, fitted phenology parameters and reference-climate predictors remain fixed. We average years within each period and calculate future-minus-baseline changes within climate model, ERA5-Land cell and phenology model.',
            f'The two models share {_n(f50.sites)} of {_n(len(climate_sites))} ERA5-Land cells with valid exposure across all climate models, years, periods, pathways and thresholds. They occupy {_n(forcing_cells)} distinct climate-forcing cells. Valid exposure requires resolved flowering and milk endpoints and a positive window. For each retained cell, future schedules used the saved spatial-fold fit assigned to that cell, with the linear base frozen and the residual correction applied without climate-period refitting. We weight ERA5-Land cells equally and describe the spread across the five climate models.',
            'A supplementary yield sensitivity applies the published early grain-filling heat coefficient from Butler and Huybers (2015) to changes in accumulated daily maximum-temperature excess above 29 °C. We recomputed the heat dose using fractional daily overlap within the saved stage windows. The calculation estimates the heat component of yield change under a transferred coefficient (Section S7).']],
    ]

    results = [
        ['3. Results', []],
        ['3.1. Residual learning improves held-out phenology predictions', [
            f'Residual correction reduced pooled native day-scale MAE in every validation design (Fig. 3). Spatial MAE declined from {_v(phen("spatial", "T").value)} to {_v(phen("spatial", "linear_MLP").value)} d, a {_v(phengain("spatial").value, 1)}% reduction; later-year MAE declined from {_v(phen("temporal_2011", "T").value)} to {_v(phen("temporal_2011", "linear_MLP").value)} d ({_v(phengain("temporal_2011").value, 1)}%). Grouped random validation gave {_v(phen("random", "T").value)} and {_v(phen("random", "linear_MLP").value)} d ({_v(phengain("random").value, 1)}%). These paired estimates use the same finite scored records for both models within each design: {_n(phen("random", "T").observations)} random, {_n(phen("spatial", "T").observations)} spatial and {_n(phen("temporal_2011", "T").observations)} later-year records. Repeated stages and years remain linked in resampling.',
            'The overall score aggregates the observation-level errors defined in Methods. Phenology MAE decreased in every temperature group in both spatial and later-year validation, by 16–40%, without a consistent temperature gradient between designs. Output-specific endpoint and duration distributions retain both favorable and unfavorable outcomes (Fig. S2). Shared weather-cell intervals condition on the fitted models. Differences among validation designs also reflect their calibration and test populations.',
            'The temperature replay tests how the saved fits respond to prescribed warming near maturity (Fig. S5). The diagnostic phase begins at milk stage, where the primary exposure window ends.']],
        ['3.2. Residual correction reduces error in a recorded-window heat-exposure indicator', [
            f'At daily Tmax ≥30 °C, spatial MAE against the recorded-window hot-day indicator decreased from {_v(heat("spatial", "T").value)} to {_v(heat("spatial", "linear_MLP").value)} d, a {_v(spatial_pct.value, 1)}% reduction (Fig. 4). The paired absolute error reduction was {_v(spatial_gain.value)} d, with a pointwise 95% interval of {_interval(spatial_gain)} d. Later-year MAE decreased from {_v(heat("temporal_2011", "T").value)} to {_v(heat("temporal_2011", "linear_MLP").value)} d ({_v(later_pct.value, 1)}%). The error reduction was {_v(later_gain.value)} d ({_interval(later_gain)} d). The corresponding simultaneous intervals for the declared two-comparison family were {_interval(spatial_gain, simultaneous=True)} and {_interval(later_gain, simultaneous=True)} d. Both remained positive after accounting for the comparison family, supporting an average exposure benefit across these two held-out prediction settings.',
            f'The spatial comparison retained {_n(spatial_gain.sequences)} recorded windows at {_n(spatial_gain.locations)} observation locations. The later-year comparison retained {_n(later_gain.sequences)} windows at {_n(later_gain.locations)} locations. Sequence errors were averaged within location before equal-location aggregation. Spatial MAE improved at {sp_fraction[0]}% of locations, worsened at {sp_fraction[1]}% and tied at {sp_fraction[2]}. Later-year proportions were {te_fraction[0]}%, {te_fraction[1]}% and {te_fraction[2]}%. Thus a lower population mean did not imply universal local improvement.',
            f'The warmest third of seasons had the largest baseline errors and absolute gains (Table S4). MAE declined from {_v(warm_sp.linear_mae_d)} to {_v(warm_sp.residual_mae_d)} d in spatial validation (gain {_v(warm_sp.gain_d)} d) and from {_v(warm_te.linear_mae_d)} to {_v(warm_te.residual_mae_d)} d in later-year validation (gain {_v(warm_te.gain_d)} d). Warmest-minus-coolest differences in absolute gain were {_v(contrast_sp.value)} d (95% interval {_interval(contrast_sp)} d) and {_v(contrast_te.value)} d ({_interval(contrast_te)} d). Both remained positive after adjustment for the two-design family. In the coolest third, spatial gain was {_v(cool_sp.gain_d)} d and later-year error increased by {_v(-cool_te.gain_d)} d. Ninety- and 150-day groupings retained the warmer-season gain pattern.',
            'Positive overall gains also occurred at 25 and 35 °C (Fig. S4).']],
        ['3.3. Regional exposure gains reflect corrections to timing and duration', [
            f'The correction changed regional window position and length differently. Regional means are provided in the Fig. 5 workbook. '
            f'In the historical application cohort, Mediterranean South mean flowering shifted from {_v(ms0.start_d)} to {_v(ms1.start_d)} d after sowing and duration from {_v(ms0.duration_d)} to {_v(ms1.duration_d)} d. Alpine South duration instead changed from {_v(al0.duration_d)} to {_v(al1.duration_d)} d. Atlantic Central changes were smaller: flowering {_v(at0.start_d)} to {_v(at1.start_d)} d and duration {_v(at0.duration_d)} to {_v(at1.duration_d)} d. These contrasts describe simulated windows, while regional accuracy gains use agreement with the pooled recorded-window reference.',
            ' '.join(attribution_sentence),
            'Attribution used identical weather for all four actual and swapped windows, with signed contributions summing to total error reduction sequence by sequence. Contributions can reinforce or oppose because changing one boundary may add hot days while changing the other removes them.',
            f'Regional accuracy gains also differed: spatial reductions were {_v(atlantic_gain.value)} d in Atlantic North and {_v(pannonian_gain.value)} d in Pannonian environments, with ten-region simultaneous intervals of {_interval(atlantic_gain, simultaneous=True)} and {_interval(pannonian_gain, simultaneous=True)} d. Regional panels retain recorded-window support (Fig. S3). ' + support_sentence + ' ' + south_sentence]],
        ['3.4. Corrected phenology changes historical exposure patterns', [
            f'Application to the larger historical common-prediction population retained {_n(ht.sequences)} sequences at {_n(ht.locations)} observation locations. Mean ≥30 °C exposure across these locations changed from {_v(ht.hot_30_d)} d with linear phenology to {_v(hm.hot_30_d)} d after correction (Fig. 6). Mediterranean South changed from {_v(ms0.hot_30_d)} to {_v(ms1.hot_30_d)} d. The regional contrasts reflect both corrected window boundaries and the local timing of hot days, rather than a uniform offset applied across Europe.',
            'These historical exposure levels are application outputs. Their increase is distinct from the reduction in error established on the recorded-window validation cohorts. Higher simulated exposure alone does not establish that every location is more accurate, and the broader application population should not be interpreted as additional independent validation.']],
        ['3.5. Phenology correction changes future exposure projections under fixed sowing', [
            f'Under SSP5–8.5, the five-climate-model mean increase in ≥30 °C exposure rose from {_v(f50.change_d)} to {_v(f51.change_d)} d after phenology correction (Fig. 7). The paired difference averaged {_v(change_effect.mean())} d, with a positive effect in all five climate models ({_v(change_effect.min())}–{_v(change_effect.max())} d). Ensemble mean absolute exposure increased from {_v(f50.baseline_exposure_d)} to {_v(f51.baseline_exposure_d)} d in the 1995–2014 baseline and from {_v(f50.future_exposure_d)} to {_v(f51.future_exposure_d)} d in 2041–2060.',
            f'Under SSP2–4.5, future exposure changed from {_v(f20.future_exposure_d)} to {_v(f21.future_exposure_d)} d and the projected increase from {_v(f20.change_d)} to {_v(f21.change_d)} d. Each change uses the corresponding phenology model’s own baseline. For both models under both pathways, the ensemble mean increase in exposure was smallest at the 35 °C threshold (Fig. S4c–d).',
            f'The paired results represent {_n(f50.sites)} common ERA5-Land cells. Retention varied by zone (Fig. 7c), with {_n(climate_support.loc["ALS", "common_sites"])} of {_n(climate_support.loc["ALS", "available_sites"])} Alpine South cells and {_n(climate_support.loc["NEM", "common_sites"])} of {_n(climate_support.loc["NEM", "available_sites"])} Nemoral cells retained. The complete-case rule therefore changes the representation of some zones more than others. The ensemble ranges describe differences among the selected climate forcings. The experiment quantifies projection sensitivity with fixed sowing and reference climate.',
            f'As an illustrative external translation rather than a European yield prediction, the transferred regression implied a mean additional mid-century heat-associated penalty under SSP5–8.5 of {_v(yield_base.additional_heat_loss_t_ha)} t ha⁻¹ with linear phenology and {_v(yield_residual.additional_heat_loss_t_ha)} t ha⁻¹ with residual ML, relative to 1995–2014. The direction of the difference persisted when the window extended to the early-dough proxy (Table S5).']]]


    discussion = [
        ['4. Discussion', []],
        ['4.1. Residual learning adds value for a defined exposure task', [
            'The tested correction reduced held-out error against the recorded-window hot-day reference by approximately one quarter in both spatial and later-year validation. This provides direct evidence of added value for an exposure application of the same frozen linear base. Pooled stage accuracy alone would not have supported that conclusion: native phenology scores combine distinct observational operators, while exposure depends jointly on flowering and milk boundaries. Evaluating the downstream quantity therefore strengthens the interpretation of improved phenology predictions.',
            'The pooled weather analysis shows where the correction improved agreement with the recorded-window indicator under historical weather. Warmer-season baseline errors were larger, leaving more scope for absolute reductions. Temperature replay addresses a different question by comparing how the saved fits respond to a prescribed perturbation. Its late-phase example concerns development after the primary exposure window.',
            'The result is consistent with using learned residuals to complement a process-based predictor (Reichstein et al., 2019) and (Ou et al., 2025), but it does not establish a general hierarchy among phenology architectures. The intervention tested here is specifically the fitted MLP correction with its documented predictors, loss, calibration groups and linear foundation. Local deterioration remains material even when the population mean improves. Applications requiring reliability at individual sites should retain that spatial heterogeneity rather than interpret the mean gain as a guarantee.']],
        ['4.2. Boundary corrections connect timing skill to exposure consequences', [
            'Under identical weather, correcting flowering changes window placement and correcting flowering-to-milk duration changes the period over which hot days accumulate. The symmetric attribution quantifies their signed contributions to exposure-error reduction without choosing one order of correction. Its paired component difference supports only the degree of contrast present in the attribution cohort. A negative contribution indicates that one correction counteracts the overall improvement; it is not a failed accounting identity or a variance share.',
            'For regional heat-exposure screening, the paired projections show how much the choice of phenology model can move the expected increase in the hot-day indicator under the same climate forcing. Impact assessments can propagate this crop-calendar sensitivity when deciding which regions merit closer evaluation. Our fixed-sowing setup isolates the model-choice effect under a common management assumption. It complements studies of European maize that let sowing dates or cultivar development times adapt to climate (Busschaert et al., 2026) and (Parent et al., 2018). The yield sensitivity transfers a predominantly rainfed US regression to European weather and uses a flowering proxy. It quantifies the heat term alone. Yield responses to water availability, cultivar and management remain outside this analysis.']],
        ['4.3. Observation, sampling and transfer limits', [
            'The pooled phenology score gives records equal weight. Historical exposure summaries weight observation locations equally after averaging their sequences, and climate exposure summaries weight retained ERA5-Land cells equally. These estimands describe the sampled populations. Stage-assessment visits constrain occupancy, leaving uncertainty in the timing of transitions and the hot days at the window boundaries. Neighboring-cell block sensitivity assesses dependence on the resampling unit but cannot eliminate uneven coverage. Bootstrap intervals condition on the selected fitted models, fixed tuning outcomes and observed sample composition; training-seed and model-refitting uncertainty remain unquantified.',
            'Finally, historical transfer does not validate development under future counterfactual climates. Temperature responses can become less certain with frequent supra-optimal conditions (Wang et al., 2015), and correction features themselves change with the simulated baseline arrival. The projected differences consequently identify an application sensitivity requiring future and geographically broader observations. They do not identify which future exposure trajectory is correct.']],
        ['5. Conclusions', [
            'An MLP correction of a frozen linear maize phenology model reduced held-out error against the pooled flowering-proxy-to-milk hot-day indicator by approximately 25% on average, with local deterioration and regional variation. Explicit exposure validation and signed date–duration error-gain attribution connect improved phenology to the application quantity being estimated.',
            'The correction also changed historical indicator values and mid-century projections under both climate pathways. The paired climate simulations demonstrate sensitivity to phenology choice under fixed sowing. Future accuracy remains untested. Native endpoint definitions, uneven regional support and uncertainty conditional on fitted models delimit the reported gains.']]]

    tail = [deepcopy(section) for section in article['sections']
            if section[0] == 'CRediT authorship contribution statement']
    tail.extend([
        ['Conflict of Interest', ['The authors declare there are no conflicts of interest for this manuscript.']],
        ['Open Research', [
            f'The versioned dataset and software (Yao et al., 2026, {REVIEW_ARCHIVE}) are packaged for confidential peer review. '
            'The archive contains the compiled phenology observations and source lineage, daily weather stores, saved fits and split memberships, '
            'numerical evidence, figure workbooks, and the code and environment specification for offline verification and numerical replay.',
            'The source phenology records come from DWD CDC (Deutscher Wetterdienst, n.d.) and C2D2 v2.0.0 (Hughes et al., 2023). '
            'The weather sources are Copernicus ERA5-Land (Muñoz-Sabater et al., 2021) and NASA NEX-GDDP-CMIP6 (Thrasher et al., 2022). '
            'The archive documents access, attribution and reuse terms for each source. '
            'The current archive is prepared for confidential peer review. A public repository DOI and final public archive are not yet assigned.']],
    ])
    for document in (article, supplement):
        email = document['email'].split(' ORCID ', 1)[0]
        document['email'] = f'{email} ORCID {CORRESPONDING_ORCID}'
        document['corresponding_author_orcid'] = CORRESPONDING_ORCID

    article.update(title=TITLE, running_title='Residual correction of a maize hot-day indicator',
        abstract=abstract, key_points=key_points, plain_language_summary=plain,
        keywords='maize phenology, residual learning, heat exposure, spatial validation, climate projections',
        sections=[['Key Points', key_points], ['Plain Language Summary', [plain]],
                  ['1. Introduction', intro], *methods, *results, *discussion, *tail],
        figure_stems=[f'fig{i}' for i in range(1, 8)], thermal_response='linear',
        model_family_count=2, published_families=list(FAMILIES),
        focused_results_profile='Residual correction, held-out exposure gains and historical/future consequences',
        methods_detail_location='Supplementary Sections S1–S7',
        publication_scope_revision='two_model_revision_20261113')
    article['tables'] = [deepcopy(table) for table in article.get('tables', [])
                         if str(table.get('caption', '')).startswith('Table 1.')]
    if article['tables']:
        article['tables'][0]['caption'] = ('Table 1. Calibration and test separation. Each outer split '
            'retains a fitted linear model and learns its residual correction using calibration groups only. '
            'Independent internal groups select optimization duration before final source-data fitting; all test observations remain excluded.')

    # Keep the editable main metric/exposure equations but remove inherited
    # model-count wording from every displayed definition and override.
    for key in ('equation_key', 'equation_definitions', 'metric_definition_overrides', 'additional_equations'):
        if key in article:
            encoded = re.sub(r'all (?:three|four|five) models', 'both models',
                             json.dumps(article[key], ensure_ascii=False))
            article[key] = json.loads(encoded)

    _supplement(supplement, historical, climate, fractions)
    _yield_supplement(supplement, yield_proof, yield_means, yield_effects)
    _clean_metadata(article, supplement, historical, climate)
    words = _check_prose(article, supplement)
    article['two_model_content']['results_words'] = words
    article['two_model_content']['abstract_words'] = len(abstract.split())
    article['two_model_content']['plain_language_words'] = len(plain.split())
    article['two_model_content']['ssp585_change'] = dict(
        linear=float(f50.change_d), residual=float(f51.change_d),
        correction=float(change_effect.mean()),
        paired_min=float(change_effect.min()), paired_max=float(change_effect.max()))
    return article, supplement


def _supplement(supplement, historical, climate, fractions):
    definitions = _equations(supplement)
    gains = historical['exposure_gains']
    attribution = historical['attribution_summary']
    temperature_cutoffs = _one(historical['temperature_cutoffs'], window_days=120)
    weather_scores = _where(historical['weather_scores'], outcome='exposure',
                            source='all', window_days=120)
    replay = _where(historical['temperature_pulse_summary'],
        phase='milk_maturity', group='below15C', warming_c=2.0)
    cold_paragraphs = [
        'Fig. S5 shows fitted-model sensitivity in a temperature replay. The example uses eligible sequences '
        'with native dated milk and black-point maturity events and mean temperature below 15 °C in the 30 d '
        'before recorded maturity. These event dates anchor a fixed interval after the primary exposure window.',
        'We added 2 °C to daily minimum and maximum temperatures during that interval, keeping sowing, the fitted '
        'parameters, reference climate and daylength fixed. Replay sampled up to 200 sequences per case, phase and '
        'original temperature stratum, with inverse-probability weights. The plotted intervals are pointwise 95% '
        'intervals from 4,000 paired whole-weather-cell draws conditional on the fitted models.',
    ]
    for protocol, label in (('spatial', 'Spatial'), ('temporal_2011', 'Later-year')):
        linear = _one(replay, protocol=protocol, metric='linear_duration_change_d')
        residual = _one(replay, protocol=protocol, metric='residual_duration_change_d')
        cold_paragraphs.append(
            f'{label} fits shortened predicted milk-to-maturity duration by {_v(-linear.value)} d '
            f'with linear thermal and {_v(-residual.value)} d with residual ML.')
    cold_paragraphs.append(
        'These changes express model behavior under a prescribed perturbation. The warmed sequences supply no '
        'observed accuracy benchmark. The pooled weather-associated validation results are in Table S4.')
    weighting_sentences = []
    for protocol, label in (('spatial', 'Spatial'), ('temporal_2011', 'Later-year')):
        descriptions = []
        for policy, policy_label in (('equal_location','equal-location'),
                                    ('equal_record','equal-window'),('equal_zone','equal-region')):
            row = _one(historical['evaluation_weight_gains'], protocol=protocol,
                source='all', policy=policy, threshold_c=30, metric='gain_days')
            descriptions.append(f'{policy_label}: {_v(row.value)} d (95% interval {_interval(row)} d)')
        weighting_sentences.append(f'{label} ≥30 °C gains were ' + '; '.join(descriptions) + '.')
    threshold_sentences = []
    for protocol, label in (('spatial', 'Spatial'), ('temporal_2011', 'Later-year')):
        pairs = []
        for threshold in (25, 30, 35):
            criteria = dict(protocol=protocol, threshold_c=threshold, metric='gain_days')
            if 'outcome' in gains:
                criteria['outcome'] = 'exposure'
            if 'en_zone' in gains:
                criteria['en_zone'] = 'all'
            row = _one(gains, **criteria)
            pairs.append(f'{_v(row.value)} d at ≥{threshold} °C')
        threshold_sentences.append(f'{label} paired mean exposure-error reductions were ' + ', '.join(pairs) + '.')
    attribution_support = []
    for protocol, label in (('spatial', 'Spatial'), ('temporal_2011', 'Later-year')):
        row = _one(attribution, protocol=protocol, threshold_c=30, en_zone='all', metric='total')
        attribution_support.append(f'{label} attribution retained {_n(row.sequences)} sequences at {_n(row.locations)} locations, with mean total gain {_v(row.value)} d (pointwise 95% interval {_interval(row)} d).')

    supplement.update(title='Supporting Information: ' + TITLE,
        figure_stems=[f'figs{i}' for i in range(1, 6)], thermal_response='linear',
        model_family_count=2, published_families=list(FAMILIES),
        publication_scope_revision='two_model_revision_20261113',
        methods_detail_location='Supplementary Sections S1–S7',
        focused_results_profile='Exposure robustness, endpoint errors, attribution support and threshold/pathway sensitivity')
    supplement['sections'] = [
        ['S1. Robustness of exposure gains', [
            'Fig. S1 reports evaluation-weight and spatial-block sensitivities for the linear versus residual ML comparison on the combined observation cohort. Primary window scores average sequences within observation location before giving locations equal weight. Equal-window and equal-region summaries assess alternative population weights. These are post-fit evaluations; no model is refitted.',
            ' '.join(weighting_sentences),
            'Shared whole-weather-cell draws preserve repeated years and linked outcomes. The 4,000 draws supply pointwise 95% intervals; Bonferroni-adjusted 97.5% individual intervals cover the two primary ≥30 °C spatial and later-year comparisons with nominal 95% family coverage. Each design has a separate ten-region family using 99.5% individual intervals. Neighboring-cell 50 and 100 km blocks at two origins assess sensitivity to spatial dependence. All intervals condition on fitted predictions and retained composition. They do not quantify ambiguity in native observation definitions.',
            f'Table S4 reports temperature-stratified exposure accuracy. Mean daily temperature is (Tmin + Tmax)/2, averaged over days 0–119 after sowing. Terciles of {_n(temperature_cutoffs.reference_weather_seasons)} distinct weather-cell/sowing-date combinations in spatial phenology validation set cutoffs of {_v(temperature_cutoffs.lower_c)} and {_v(temperature_cutoffs.upper_c)} °C. Full-precision cutoffs are shared across models and validation designs. Groups are independent of predicted stage dates. Scores average absolute sequence errors within each location and temperature group before giving locations equal weight; locations can occur in more than one group.',
            'Temperature diagnostics use 4,000 paired whole-weather-cell draws shared across all groups. Pointwise 95% intervals accompany a six-comparison family per outcome (three groups × two designs; Bonferroni 99.17% individual intervals). Warmest-minus-coolest gain contrasts form a two-design family per outcome (97.5% intervals). These post-fit diagnostics do not select models. Ninety- and 150-day definitions provide sensitivity analyses in Supplementary Data 1.']],
        ['S2. Endpoint and duration error distributions', [
            'Fig. S2 retains absolute flowering-proxy, milk and flowering-to-milk duration discrepancies by held-out design for both models. The distributions include improved and worsened outcomes; a lower aggregate mean does not establish uniformly accurate endpoints. The reference uses retained native dated-event dates or stage-assessment visit dates. A visit establishes occupancy on the recorded day. Overall phenology scores use the observation-level error operators defined in Methods.',
            'The two models use the same finite records within each comparison. Validation designs retain their own support and are not identical populations under different temperature treatments. For assessments, zero distance to a simulated occupancy interval indicates compatibility on the recorded day, not recovery of an exact unobserved boundary (Eq. S7).']],
        ['S3. Regional error-gain attribution and support', [
            'Fig. S3 gives complete regional date and duration contributions, total gain and the paired duration-minus-date difference, together with actual and counterfactual support. ' + ' '.join(attribution_support),
            'For each sequence, Eq. S8 evaluates the two actual windows and both swapped date–duration windows under identical daily weather. A window must have positive finite duration and both boundaries inside the same forcing horizon. A failed counterfactual removes that sequence from every attribution component; it is never clipped and missing exposure is never assigned zero. The support table records eligibility losses explicitly.',
            'The signed date and duration components sum exactly to linear minus corrected absolute exposure error. Averaging first within observation location and then across locations preserves that identity. Total gain is recomputed on this exact cohort, so differences from primary validation gains can reflect support. A positive component reduces error; a negative component increases it. Component magnitudes are not variance shares. Relative component importance requires the paired component-difference interval, rather than separate significance tests of the two components.',
            'Regional summaries retain sample sizes. Ten-region simultaneous gain bands are separate within spatial and later-year validation; component intervals are pointwise unless explicitly marked otherwise. Fixed-weather attribution describes the accounting consequences of changing boundaries and does not prove a physiological mechanism.']],
        ['S4. Threshold and climate-pathway sensitivity', [
            ' '.join(threshold_sentences) + ' Fig. S4 shows each model’s MAE alongside the reductions in days and percentages. In both validation designs, the 35 °C threshold yielded the largest percentage reduction and the smallest reduction in days.',
            'Future panels retain SSP2–4.5 and SSP5–8.5, thresholds of 25, 30 and 35 °C, the 1995–2014 baseline and 2041–2060 future period. Both phenology models use the same retained ERA5-Land cells across forcing models, years, periods and thresholds. Each cell uses its rounded median recorded sowing day and the containing climate-forcing cell. Period means are averaged independently before future-minus-baseline differences are calculated within forcing model and ERA5-Land cell.',
            'GCM-specific trajectories and ensemble ranges describe the five selected climate forcings, not confidence intervals or probabilities of total projection uncertainty. Exposure remains a window-overlap indicator rather than a validated injury or yield response. Neither the higher corrected future estimates nor their pathway differences establish future accuracy.']],
        ['S5. Essential methods and reproducibility', [
            'DWD contributes 191,941 dated events and C2D2 contributes 28,340 assessments (Deutscher Wetterdienst, n.d.; Hughes et al., 2023). Table S1 preserves native DWD event criteria; the complete 63-row BBCH dictionary and reporting-statistic flags remain in the numerical archive (ARVALIS, 2014) and (Licht, 2026). Harmonized stage labels do not establish identical biological onsets. Source-calendar exclusions and March–July sowing restrictions remain traceable to original record identities.',
            'Historical forcing uses containing 0.1° ERA5-Land cells, daily Tmin/Tmax and daylength for 367 d after sowing, plus fixed reference climate (Muñoz-Sabater et al., 2021). EnS v8 zones define the regional groups (Metzger, 2018). See Table S2. Source-specific observation locations remain distinct even when they share a weather cell. This distinction is retained in equal-location aggregation and shared-cell resampling.',
            'Five grouped random folds, five buffered spatial folds and one pre-2011/later-year split supply eleven matched cases. The reported linear parameters are preserved; the correction adds a new MLP without changing that base. Source-only internal selection, excluded-group linear teachers and source-only feature normalization exclude target labels throughout. Neural seeds are 17 plus outer-fold index. Table S3 lists optimizer and budget settings.',
            'Linear fitting jointly estimates positive stage thresholds under the mixed observation objective. Residual features use current and previous teacher dates, stage identity, sowing and reference climate, weather moments through the teacher arrival, trailing 7 and 30 d moments, and cumulative linear thermal time. Residual training uses three excluded-group teachers wherever groups permit; nested teacher selection uses only the remaining source groups. Standardization is recomputed on each eligible source subset. Nondecreasing output ordering permits tied evaluation dates; unavailable linear endpoints remain unavailable.',
            'The eight editable equations specify reference climate, linear development, residual correction, the mixed calibration loss, native assessment likelihood, calibration weights, native assessment error and exposure-error attribution. Source/output hashes bind the selected two-model evidence to saved fits and forcing. Numerical figure workbooks retain support and component identities. The publication package records its reconstruction commands; original fitted artifacts are preserved internally.']],
        ['S6. Fitted-model temperature replay', cold_paragraphs],
        ['Supplementary equations', [definitions[f'S{i}'] for i in range(1, 9)]]]
    available_tables = supplement.get('tables', [])
    native = deepcopy(next(table for table in available_tables
                           if str(table.get('caption', '')).startswith('Table S1.')))
    native['caption'] = ('Table S1. Native recorded event criteria and harmonized output labels. '
        'Full individual BBCH assignments are in the archived crosswalk; output labels do not establish '
        'identical biological onsets.')
    native['headers'] = ['Harmonized output', 'BBCH code', 'Recorded event criterion']
    catalog = pd.read_csv(ROOT/'data/other/environmental_zones/zone_catalog.csv')
    zone_names = catalog.set_index('en_zone').en_zone_name
    zones = dict(caption='Table S2. Environmental-zone codes used in the regional comparisons. '
        'Names follow the published EnS v8 classification (Metzger, 2018).',
        headers=['Code','Environmental zone'],rows=[[z,zone_names.loc[z]] for z in ZONES])
    tables = [native, zones]
    for table in tables:
        table['after_section'] = 'S5. Essential methods and reproducibility'
    tables.append(dict(
        caption='Table S3. Settings for the two reported models. Internal source groups select settings; target observations remain excluded. Both use joint assessment weight 0.25 and dated-event loss divisor 10 d. The assessment scale starts at 2 d, is constrained to 0.5–15 d and is fitted using calibration groups only.',
        headers=['Model', 'Structure and calibration settings'],
        rows=[['Linear thermal (T)',
               'Triangular thermal response, cardinal temperatures 8/30/44 °C; seventeen positive ordered thresholds; Adam 0.008, gradient norm cap 5; candidate budgets 80, 160 and 320 updates. Original fitted parameters remain unchanged.'],
              ['Residual ML',
               'Additive correction to the same frozen linear base; three-fold excluded-group linear teachers with source-only nested selection and feature normalization; 48/32 hidden units, GELU, AdamW 0.003, weight decay 0.001, gradient norm cap 5; candidates 0/80/160/320 updates with boundary extensions 640/1280/2560; seed 17 + outer-fold index.']],
        after_section='S5. Essential methods and reproducibility', column_widths_cm=[4.2, 11.8]))
    weather_rows = []
    for protocol, label in (('spatial', 'Spatial'), ('temporal_2011', 'Temporal')):
        for condition, condition_label in enumerate(('Coolest third', 'Middle third', 'Warmest third')):
            row = _one(weather_scores, protocol=protocol, condition=condition)
            weather_rows.append([label, condition_label, _n(row.sequences), _n(row.locations),
                _v(row.linear_mae_d), _v(row.residual_mae_d),
                f'{_v(row.gain_d, 3)} ({_v(row.gain_low, 3)} to {_v(row.gain_high, 3)})'])
    tables.append(dict(
        caption='Table S4. Heat-exposure accuracy under different seasonal temperatures. Exposure counts overlap with days having Tmax ≥30 °C. Temperature groups use the same fixed 120-day weather window and full-precision tercile cutoffs in both validation designs. Positive reductions favor residual ML; negative reductions indicate higher error. Intervals are pointwise 95% whole-weather-cell bootstrap intervals. All six groups meet the recorded-support criterion; simultaneous intervals and temperature-window sensitivities are provided in Supplementary Data 1.',
        headers=['Validation', 'Temperature group', 'Windows', 'Locations',
                 'Linear MAE (d)', 'Residual ML MAE (d)', 'Reduction (d; 95% interval)'],
        rows=weather_rows, after_section='S5. Essential methods and reproducibility',
        column_widths_cm=[1.7, 2.5, 1.7, 1.9, 1.9, 2.2, 4.1]))
    supplement['tables'] = tables


def _yield_supplement(supplement, proof, means, effects):
    section = 'S7. Yield sensitivity to early reproductive heat'
    paragraphs = [
        'We used the early grain-filling heat term in Butler and Huybers (2015, Eq. 4), fitted to US maize yields. '
        'The dose H is Σq wq max(Tmax,q − 29 °C, 0), in °C d, where wq is the overlap of calendar day q with the '
        'predicted stage window in Eq. (3). The transferred additional heat-associated yield loss is c × (Hfuture − Hbaseline), '
        f'where c = {LOSS_PER_DEGREE_DAY:.3f} t ha⁻¹ per °C d is the magnitude of the published mean early grain-filling coefficient. '
        'The regression’s growing-degree-day terms, other phase effects and technology trend are outside this sensitivity.',
        f'The R1–R3 window retains all {_n(proof["publication_cells"])} published climate cells. The R1–R4 window approaches '
        'the source regression’s silking-to-dough phase. R1 and R4 are harmonized flowering and early-dough proxies. '
        f'Both windows are also shown on the same {_n(proof["common_sensitivity_cells"])} cells with finite positive '
        'windows for both models in every simulated year and climate model. We averaged within each period before differencing, '
        'then weighted retained weather cells and climate models equally.',
        'The transferred penalty provides an illustrative heat-only sensitivity. The published coefficient varies across '
        'US states, and its applicability to European cultivars, irrigation and stage definitions remains untested. '
        'Ranges in Table S5 describe the five climate models and exclude coefficient and transfer uncertainty.',
    ]
    supplement['sections'].insert(-1, [section, paragraphs])
    rows = []
    for scenario, pathway in (('ssp245', 'SSP2–4.5'), ('ssp585', 'SSP5–8.5')):
        for support, window in (('published', 'R1_R3'), ('both_windows', 'R1_R3'), ('both_windows', 'R1_R4')):
            selection = dict(scenario=scenario, support=support, window=window)
            linear = _one(means, family='T', **selection)
            residual = _one(means, family='linear_MLP', **selection)
            paired = _one(effects, **selection)
            rows.append([pathway, window.replace('_', '–'), _n(linear.cells),
                _v(linear.additional_heat_loss_t_ha), _v(residual.additional_heat_loss_t_ha),
                f'{_v(paired["mean"])} ({_v(paired["min"])}–{_v(paired["max"])})'])
    supplement['tables'].append(dict(
        caption='Table S5. Transferred additional heat-associated yield penalties in 2041–2060 relative to '
                '1995–2014 (t ha⁻¹). The final column gives the paired residual-minus-linear difference and '
                'the range across the five climate models.',
        headers=['Pathway', 'Window', 'Cells', 'Linear thermal', 'Residual ML', 'Paired difference (range)'],
        rows=rows, after_section=section, column_widths_cm=[2.3, 1.8, 1.7, 2.3, 2.3, 5.6]))


def _clean_metadata(article, supplement, historical, climate):
    """Remove stale scientific descriptors while leaving packaging to the caller."""
    descriptor = dict(primary_families=list(FAMILIES), evidence_folder=str(OUT),
        tested_effect='MLP residual correction versus the same frozen linear base',
        primary_exposure_family_size=2, regional_gain_family_size_per_design=10,
        validation_designs=list(PROTOCOLS), inference='conditional on saved fitted models')
    # These inherited dictionaries encode different comparisons; retaining them
    # would make machine-readable manuscript metadata contradict the visible text.
    obsolete = ('three_model_content', 'site_accuracy_evidence', 'europe_exposure_evidence',
        'revision_evidence', 'ssp_analysis', 'publication_model_selection',
        'publication_scope_revision', 'figure_organization', 'publication_model_count',
        'publication_scope', 'statistical_references', 'thermal_curvature',
        'regional_effects', 'regional_interactions', 'supplementary_citation_audit')
    available_references = set(article.get('references', [])) | set(supplement.get('references', []))
    for content in (article, supplement):
        for key in obsolete:
            content.pop(key, None)
        content['two_model_content'] = deepcopy(descriptor)
        content['publication_scope_revision'] = 'two_model_revision_20261113'
        content['model_family_count'] = 2
        content['published_families'] = list(FAMILIES)
        content['published_protocols'] = list(PROTOCOLS)
        content['thermal_response'] = 'linear'
        cited = ('ARVALIS,', 'Deutscher Wetterdienst,', 'Fox,', 'Hughes,',
            'Jones,', 'Kumudini,', 'Licht,', 'Lizaso,', 'Metzger,', 'Minoli,',
            'Muñoz-Sabater,', 'Ou,', 'Ploton,', 'Reichstein,', 'Roberts,',
            'Thrasher,', 'Wallach,', 'Wang, N.', 'Willmott,')
        content['references'] = [reference for reference in content.get('references', [])
            if reference.startswith(cited)]
    supporting_citations = ('ARVALIS,', 'Deutscher Wetterdienst,', 'Hughes,',
                           'Licht,', 'Metzger,', 'Muñoz-Sabater,', 'Thrasher,')
    supplement['references'] = sorted((reference for reference in available_references
        if reference.startswith(supporting_citations)), key=str.casefold)
    supplement['references'].append(YIELD_REFERENCE)
    supplement['references'].sort(key=str.casefold)
    article['references'] = sorted([*article['references'], YIELD_REFERENCE,
        'Busschaert, L., Deketelaere, V., Thiery, W., Raes, D., & De Lannoy, G. J. M. (2026). '
        'Future projections of European maize yields using AquaCrop with an adaptive growing season. '
        'European Journal of Agronomy, 173, 127920. https://doi.org/10.1016/j.eja.2025.127920',
        'Parent, B., Leclere, M., Lacube, S., Semenov, M. A., Welcker, C., Martre, P., & Tardieu, F. (2018). '
        'Maize yields over Europe may increase in spite of climate change, with an appropriate use of the genetic variability of flowering time. '
        'Proceedings of the National Academy of Sciences, 115(42), 10642–10647. https://doi.org/10.1073/pnas.1720716115',
        RELEASE_REFERENCE], key=str.casefold)

