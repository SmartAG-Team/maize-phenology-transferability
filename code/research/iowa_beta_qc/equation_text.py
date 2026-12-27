"""Formal, equation-local notation for the frozen Iowa17 implementation."""

from copy import deepcopy

METRIC_DEFINITIONS = {
    '1': (
        'Here, MAE is mean absolute temporal error in days; i = 1, …, N indexes the N scored observation records, '
        'and eᵢ is the signed temporal error in days for record i. For a DWD stage date, eᵢ = t̂ᵢ,ₕᵢ − dᵢ, '
        'where dᵢ is the observed day after sowing, hᵢ is the observed Iowa stage (1 = VE, …, 17 = R6), '
        'and t̂ᵢ,ₕᵢ is its simulated arrival day after sowing. For a C2D2 visit, eᵢ = ûᵢ − dᵢ, where dᵢ is '
        'the visit day after sowing and ûᵢ is the closest day in the closed simulated interval from arrival at '
        'the recorded stage to arrival at the next retained stage (Eq. S8). A compatible visit has eᵢ = 0; '
        'this does not identify its unobserved stage-onset date. Each scored record has equal weight.'),
    '2': (
        'Here, Bias is the mean signed temporal error in days; i = 1, …, N indexes the same N scored '
        'observation records as in Eq. (1), and eᵢ is simulated arrival minus observed day for a DWD date, '
        'or closest simulated stage-interval day minus visit day for a C2D2 record. All times are days '
        'after sowing. Positive eᵢ and positive Bias indicate late simulated development; negative values '
        'indicate early development. Primary model comparisons retain identical records with finite '
        'temporal errors for all five model families.'),
}

SUPPLEMENTARY_DEFINITIONS = {
    'S1': (
        'Here, MAT is reference mean annual air temperature (°C); a indexes the 30 calendar years '
        '1981–2010, Nₐ is the number of calendar days in year a, and q = 1, …, Nₐ indexes those days. '
        'Tmin and Tmax, each indexed by year a and day q, are daily minimum and maximum air temperatures (°C) at the reference '
        'weather-grid cell. The inner average gives each day equal weight within its year, and the '
        'outer average gives each year equal weight.'),
    'S2': (
        'Here, T is daily mean air temperature (°C), calculated as the arithmetic mean of the daily '
        'minimum and maximum temperatures; r(T) is the thermal-time increment (°C d) contributed by '
        'one daily step. The fixed base, optimum and maximum temperatures are 8, 30 and 44 °C, '
        'respectively, and the maximum increment is 22 °C d. The response is zero outside the stated '
        'temperature range. These cardinal temperatures remain fixed across models and folds; '
        'they are not fitted physiological estimates.'),
    'S3': (
        'Here, rα(T) is the nonlinear daily thermal-time increment (°C d), r(T) is the piecewise '
        'linear increment in Eq. (S2), and α is a dimensionless exponent selected from 0.125, 0.25, '
        '0.5, 0.75 and 1 using calibration-only validation. The constant 22 has units °C d. '
        'C(d) is cumulative thermal time (°C d) through integer day d after sowing; q = 0, …, d '
        'indexes daily weather, T with subscript q is its daily mean temperature, and C(−1) = 0. The arrival t̂ₕ is '
        'in days after sowing; h = 1, …, 17 indexes VE, V1–V9, VT and R1–R6, and θₕ is the '
        'corresponding positive, ordered thermal threshold (°C d). The crossing is interpolated '
        'between adjacent cumulative values, with a daily-increment denominator floor of 0.01 °C d '
        'and a lower date limit of zero. An unreached threshold remains unavailable at evaluation. '
        'Each thermal model has one threshold vector shared across calibration locations and years '
        'within a fold. Weighted medians of source-date thermal times initialize the thresholds; '
        'the joint loss in Eq. (S4) determines their fitted values.'),
    'S4': (
        'Here, ℒ is the dimensionless joint calibration loss. Index i runs over eligible DWD date '
        'records and j over eligible C2D2 visit records; tᵢ is the observed day after sowing, hᵢ is '
        'its Iowa stage (1–17), and t̂ᵢ,ₕᵢ is its modelled arrival day. For visit j, dⱼ is the visit '
        'day after sowing and cⱼ ∈ {1, …, 17} is its recorded retained-stage category; p with category subscript cⱼ, evaluated at dⱼ, is '
        'the model probability of that category on that day (Eq. S5). The numerical probability '
        'floor ε = 10⁻¹⁰ is dimensionless. The date-error divisor is 10 days, λ = 0.25 is the fixed '
        'dimensionless visit-loss coefficient, and wᵢ and vⱼ are separate normalized calibration '
        'weights (Eq. S7). ℛ contains applicable explicit penalties with fixed coefficient 0.001: '
        'the squared departure of the unconstrained log day-scale parameter from log(2), and the '
        'RF/MLP adjacent-arrival reversal penalty, evaluated using dates numerically expressed in '
        'days. Neural optimizer weight decay is specified separately. Fitted parameters and the '
        'uncertainty scale vary during calibration; penalty coefficients and λ remain fixed.'),
    'S5': (
        'Here, t̂ₕ is simulated arrival at Iowa stage h, τₕ is its cumulative maximum over stages '
        'g = 1, …, h, and d is a visit day; all three are days after sowing. Index h = 1, …, 17 '
        'orders VE, V1–V9, VT and R1–R6. The source-fitted positive scale sday is constrained '
        'to 0.5–15 days, and σ(z) = 1/[1 + exp(−z)] is the logistic function of the dimensionless '
        'argument z. The arrival probability aₕ(d) yields provisional category probabilities p̃ₖ(d): '
        'k = 0 denotes before VE, k = 1, …, 16 the retained intermediate stages, and k = 17 R6. '
        'Final probabilities pₖ(d) apply the dimensionless floor ε = 10⁻¹⁰ and normalize over '
        'b = 0, …, 17, so their sum is one. During observation-link evaluation, nonfinite arrivals '
        'are replaced by day 10,000 (negative infinity by day zero) before cumulative ordering. '
        'These numerical link safeguards do not supply missing arrival dates for temporal scoring. '
        'Reporting-statistic labels do not shift the simulated schedule.'),
    'S6': (
        'Here, t̂ₕ is the blended arrival day after sowing at stage h = 1, …, 17; t̂ₕ,MLP and '
        't̂ₕ,NL are the MLP and nonlinear thermal arrival days for the same sequence and stage. '
        'The two-element vector x contains reference MAT and diurnal temperature range (both °C). '
        'Each component is centred and standardized with calibration-location means and standard '
        'deviations, with a 0.1 °C standard-deviation floor. The dimensionless distance δ(x) is '
        'Euclidean distance to the nearest source location in that standardized space. The '
        'dimensionless radius ρ is the 95th percentile of source nearest-other-location distances, '
        'with a minimum of 10⁻⁶; a single source location uses ρ = 1. The dimensionless MLP '
        'weight w(x) lies in [0, 1], and 10⁻¹² prevents division by zero. The formula applies '
        'when both component dates are available; the sole available component is used when '
        'only one is available, and the blend remains unavailable when neither is available. '
        'A component is available only for a finite arrival inside its archived weather horizon.'),
    'S7': (
        'Here, wᵢ and vⱼ are dimensionless weights for DWD date record i and C2D2 point-visit '
        'record j, normalized separately to sum to one. D and V identify these two observation '
        'sources. Kᴅ and Kᵥ count their represented stage categories; they are not fixed at 17. '
        'For source Q ∈ {D, V} and represented category k, S with subscripts Q, k counts supporting source-specific '
        'weather locations, Y with subscripts Q, ℓ, k counts represented planting years at location ℓ, and N with subscripts Q, ℓ, a, k '
        'counts eligible records for that location, planting year a and category. Locations are '
        'identified by observation source and weather-grid cell. In the date formula hᵢ ∈ {1, …, 17} '
        'is the observed stage; in the visit formula cⱼ ∈ {1, …, 17} is its point-stage category. '
        'The subscripts ℓᵢ, aᵢ and ℓⱼ, aⱼ identify each record’s location and planting year. '
        'All counts are recomputed within the eligible calibration subset. The hierarchy balances '
        'categories, locations, years and records successively; the evaluation means in Eqs. (1) '
        'and (2) instead give each scored record equal weight.'),
    'S8': (
        'Here, i indexes a scored C2D2 visit; dᵢ is its visit day after sowing and hᵢ ∈ {1, …, 17} '
        'is its observed retained Iowa stage (VE, V1–V9, VT and R1–R6). The lower boundary '
        't̂ᵢ,ₕᵢ is simulated arrival at that stage, and Uᵢ is simulated arrival at the next retained '
        'stage. R6 has Uᵢ = +∞. If a nonterminal next arrival is missing, Uᵢ = +∞ is used only '
        'for visits within the archived 0–366-day window, representing right-censored development. '
        'A missing current-stage arrival always remains unscored, as does a missing next arrival '
        'for a visit outside that window. The projected day ûᵢ is the closest point in the closed '
        'interval [t̂ᵢ,ₕᵢ, Uᵢ], and eᵢ = ûᵢ − dᵢ is the signed temporal error; all finite times '
        'and errors are in days. Positive errors indicate late simulated development and negative '
        'errors early development. Closed endpoints and interval interiors score zero, including '
        'ties between adjacent stages. This measures temporal consistency with a stage-at-visit '
        'constraint and does not estimate an unobserved onset date.'),
}

BETA_DEFINITION = (
    'Here, rβ(T) is the daily thermal-time increment (°C d) of the normalized beta temperature '
    'response (Yin et al., 1995), and T is daily mean air temperature (°C). The fixed base, '
    'optimum and maximum temperatures are 8, 30 and 44 °C; 22 °C d is the increment at the '
    'optimum. The dimensionless curvature κ is positive and selected using calibration-only '
    'validation. Both temperature ratios and the exponent 22/14 are dimensionless. The '
    'response is zero at and outside its cardinal endpoints and reaches its unique maximum '
    'at 30 °C. C(d) is cumulative thermal time (°C d) through integer day d after sowing; '
    'q = 0, …, d indexes daily weather, T with subscript q is its daily mean temperature, '
    'and C(−1) = 0. The arrival t̂ₕ is in days after sowing; h = 1, …, 17 orders VE, V1–V9, '
    'VT and R1–R6, and θₕ is its positive, ordered thermal threshold (°C d). The 17 thresholds '
    'are jointly optimized against the date and visit losses in Eq. (S4), with one vector '
    'shared across calibration locations and years within each model and fold. Weighted '
    'medians of source-date thermal times provide initial values only. H is the number of '
    'valid weather days in the sequence, and dₕ is the first integer day on which cumulative '
    'progress reaches θₕ. The same crossing rule applies to the linear response in Eq. (S2). '
    'Crossings are interpolated between adjacent cumulative values; εᵣ = 0.01 °C d is the '
    'daily-increment denominator floor, and the lower date limit is zero. If the crossing '
    'set is empty, arrival remains unavailable at evaluation. The calibration-only time '
    't̂ with superscript fit uses a linear tail extension when no crossing exists, with '
    'εtail = 0.1 equivalent °C d per day as its mean-rate floor. This numerical extension '
    'provides a finite fitting loss and is excluded from evaluation and reported arrival dates.')

def metric_definition(number, *, model_family_count=6):
    from .terminology import paper_language
    count = {6: 'six', 7: 'seven'}.get(model_family_count, str(model_family_count))
    return paper_language(METRIC_DEFINITIONS[str(number)].replace('all five model families', 'all ' + count + ' model families'))

def supplementary_definition(number, *, thermal_response='power'):
    from .terminology import paper_language
    key = str(number)
    key = key if key.startswith('S') else 'S' + key
    if thermal_response not in ['power', 'beta']:
        raise ValueError('Unknown thermal-response equation profile: ' + str(thermal_response))
    if key == 'S3' and thermal_response == 'beta':
        return paper_language(BETA_DEFINITION)
    text = SUPPLEMENTARY_DEFINITIONS[key]
    if thermal_response == 'beta':
        text = text.replace('nonlinear thermal', 'beta thermal')
    return paper_language(text)

def definitions_for(content, *, supplementary=False):
    if supplementary:
        if content.get('publication_equation_definitions'):
            return dict(content['publication_equation_definitions'])
        definitions = {number: supplementary_definition(number, thermal_response=content.get('thermal_response', 'power'))
                       for number in SUPPLEMENTARY_DEFINITIONS}
        definitions.update({number: record['definition'] for number, record in content.get('diagnostic_equations', {}).items()})
        if content.get('scientific_language_revision'):
            from .scientific_language import nested
            definitions = nested(definitions)
        return definitions
    from .terminology import paper_language
    definitions = {number: metric_definition(number, model_family_count=content.get('model_family_count', 6))
                   for number in METRIC_DEFINITIONS}
    overrides=content.get('metric_definition_overrides')
    if overrides is not None:
        if set(overrides)!=set(METRIC_DEFINITIONS):
            raise ValueError('Metric notation overrides must define equations 1 and 2')
        definitions={number:paper_language(overrides[number]) for number in METRIC_DEFINITIONS}
    for number in sorted(content.get('additional_equations', {}), key=int):
        if number in definitions or int(number) <= 2:
            raise ValueError('Additional equations must follow the primary metric equations')
        definitions[number] = paper_language(content['additional_equations'][number]['definition'])
    if content.get('scientific_language_revision'):
        from .scientific_language import nested
        definitions = nested(definitions)
    return definitions

def prepare_equation_content(content, *, supplementary=False):
    """Insert formal definition paragraphs; equations render directly before them.

    This is idempotent and leaves existing scientific prose and frozen data intact.
    Writers may call it before saving JSON so all deliverables share the text.
    """
    from .terminology import paper_content
    result = deepcopy(content)
    if result.get('publication_scope_revision') != 'two_model_revision_20261113':
        result = paper_content(result)
    all_definitions = definitions_for(result, supplementary=supplementary)
    definitions = (all_definitions if supplementary else
                   {number: all_definitions[number] for number in METRIC_DEFINITIONS})
    previous = result.get('equation_definitions', {})
    if not supplementary:
        # Additional formula definitions belong to their method sections. Remove
        # previous versions before reinserting so updates are idempotent even
        # when their text or target section has changed.
        additional = result.get('additional_equations', {})
        managed = {all_definitions[number] for number in additional}
        managed.update(previous[number] for number in additional if number in previous)
        result['sections'] = [[label, [text for text in paragraphs if text not in managed]]
                              for label, paragraphs in result['sections']]
    metric_section = result.get('metric_equation_section', '2.8.')
    candidates = [(index, label, paragraphs) for index, (label, paragraphs) in enumerate(result['sections'])
                  if (label in ['Model equations', 'Supplementary equations'] if supplementary
                      else label.startswith(metric_section))]
    if len(candidates) != 1:
        raise ValueError('Exactly one equation-bearing section is required')
    index, label, paragraphs = candidates[0]
    paragraphs = list(paragraphs)
    for number, text in previous.items():
        if number in definitions and text in paragraphs:
            paragraphs[paragraphs.index(text)] = definitions[number]
    present = [text in paragraphs for text in definitions.values()]
    if any(present) and not all(present):
        raise ValueError('Equation definitions must be complete and ordered')
    if not any(present):
        if supplementary:
            paragraphs = [*definitions.values(), *paragraphs]
        else:
            paragraphs = [*paragraphs[:1], *definitions.values(), *paragraphs[1:]]
    result['sections'][index] = [label, paragraphs]
    positions = [paragraphs.index(text) for text in definitions.values()]
    if positions != sorted(positions):
        raise ValueError('Equation definitions must follow equation-number order')
    if not supplementary:
        groups = {}
        for number in sorted(result.get('additional_equations', {}), key=int):
            metadata = result['additional_equations'][number]
            matches = [i for i, (section, _) in enumerate(result['sections'])
                       if section.startswith(metadata['section'])]
            if len(matches) != 1:
                raise ValueError('Exactly one method section is required for equation ' + number)
            groups.setdefault(matches[0], []).append(all_definitions[number])
        for section, texts in groups.items():
            label, paragraphs = result['sections'][section]
            result['sections'][section] = [label, [*paragraphs[:1], *texts, *paragraphs[1:]]]
    result['equation_definitions'] = dict(all_definitions)
    result['equation_key'] = ' '.join(all_definitions.values())
    return result

def equation_before(content, paragraph):
    """Return the equation whose immediate definition is this paragraph."""
    return next((number for number, text in content.get('equation_definitions', {}).items()
                 if paragraph == text), None)
