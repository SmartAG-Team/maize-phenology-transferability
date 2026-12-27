"""Integrate the fixed-weather mechanism evidence into the current article."""
import json
import re
import pandas as pd
from .timing_exposure import OUT

MAIN_FIGURES={'fig8':'fig9','fig9':'fig10','fig10':'fig11','fig11':'fig8'}


def renumber_references(text):
    return re.sub(r'\b(Figs?\.\s*)(8|9|10|11)(?!\d)',
        lambda m:m[1]+MAIN_FIGURES['fig'+m[2]][3:],text)


def _renumber(value):
    if isinstance(value,str):return renumber_references(value)
    if isinstance(value,list):return [_renumber(x) for x in value]
    if isinstance(value,dict):return {k:_renumber(v) for k,v in value.items()}
    return value


def integrate(article,supplement):
    path=OUT/'verification.json'
    if not path.is_file():return article,supplement
    proof=json.loads(path.read_text())
    if not proof['complete']:raise ValueError('Timing/exposure analysis is incomplete')
    table=pd.read_csv(OUT/'contribution_summary.csv')
    def value(protocol,ensemble,zone,metric):
        q=table[(table.protocol==protocol)&(table.ensemble==ensemble)&
            (table.en_zone==zone)&(table.metric==metric)&(table.threshold_c==30)]
        if len(q)!=1:raise ValueError('Nonunique contribution estimate')
        return float(q.iloc[0].value)
    mds_d=value('model_spread','all_five','MDS','abs_duration')
    mds_s=value('model_spread','all_five','MDS','abs_timing')
    all_d=value('model_spread','all_five','all','abs_duration')
    all_s=value('model_spread','all_five','all','abs_timing')
    four_d=value('model_spread','without_linear','MDS','abs_duration')
    four_s=value('model_spread','without_linear','MDS','abs_timing')
    opposing=value('model_spread','all_five','MDS','opposing')
    surface=pd.read_csv(OUT/'controlled_sensitivity.csv')
    def sensitivity(shift,extension,metric):
        q=surface[(surface.threshold_c==30)&surface.en_zone.eq('MDS')&
            surface.start_shift_d.eq(shift)&surface.duration_change_d.eq(extension)]
        assert len(q)==1
        return float(q.iloc[0][metric])
    start_effect=sensitivity(5,0,'mean_absolute_change_d')
    duration_effect=sensitivity(0,5,'mean_change_d')

    # Preserve the accepted opening and explicit third-sentence structure comparison.
    beginning='. '.join(article['abstract'].split('. ')[:3])+'. '
    article['abstract']=(beginning+
        'Tests across locations, years and warm seasons evaluated timing predictions. '
        'We separated timing and duration effects under fixed weather and assessed future exposure using five climate models. '
        f'Mean absolute duration and flowering-date contributions to historical exposure disagreement at the 30 °C threshold were {mds_d:.2f} and '
        f'{mds_s:.2f} d in Mediterranean South; their ordering reversed across the full retained cohort. '
        'Across four models, SSP5-8.5 flowering-to-milk exposure to daily maxima ≥30 °C increased by '
        '3.84–4.29 d in 2041–2060 relative to 1995–2014. Mediterranean South consistently had the highest '
        'future absolute exposure, although the region with the largest increase varied. '
        'Heat-exposure uncertainty therefore requires explicit assessment of both stage timing and duration, alongside climate forcing.')
    article['key_points']=[
        'Flowering-date shifts and duration changes alter heat exposure through different pathways that can reinforce or offset each other.',
        'Duration differences have larger exposure effects in Mediterranean South; flowering-date effects are larger across all retained locations.',
        'Mediterranean South remains the leading future absolute heat-exposure hotspot across phenology and climate models.']
    sections=dict(article['sections'])
    sections['2.8. Weather-exposure assessment'].append(
        'To identify how stage predictions affect exposure, daily weather was held fixed while flowering date and '
        'flowering-to-milk duration were changed independently. Exposure differences were split symmetrically '
        'between these factors using both orders of change. The same accounting was applied to all ten model '
        'pairs and to recorded-versus-simulated windows. Comparisons were averaged within sequence and observation '
        'location before equal-location aggregation. Controlled date shifts and duration changes used a common '
        'matched cohort (Section S20).')
    new_results=[
        f'All {proof["common_counterfactual_sequences"]:,} common historical sequences supported the four '
        'counterfactual windows for every model pair without boundary clipping (Fig. 11). Across retained '
        f'locations, mean absolute contributions to exposure disagreement were {all_s:.2f} d for flowering-date '
        f'shifts and {all_d:.2f} d for duration changes. In Mediterranean South, the ordering reversed: '
        f'duration contributed {mds_d:.2f} d and flowering date {mds_s:.2f} d. Excluding linear thermal on '
        f'identical sequences retained the ordering, with contributions of {four_d:.2f} and {four_s:.2f} d. '
        'These are magnitudes of conditional accounting effects, not additive variance shares.',
        f'The controlled ±10 d grid retained {proof["controlled_eligible_sequences"]:,} recorded spatial '
        f'sequences, excluding {proof["controlled_excluded_sequences"]:,} whose shorter or boundary-adjacent '
        'windows could not support every change. At the 19 matched Mediterranean South locations '
        '(40 sequences), a 5 d flowering delay changed exposure by an average absolute '
        f'{start_effect:.2f} d, while a 5 d duration extension added {duration_effect:.2f} hot days. '
        'This is a fixed-weather sensitivity at the retained locations, not a population-wide biological '
        'response. Recorded-window error decompositions showed the same regional duration emphasis '
        'under both spatial and later-year validation (Fig. S18).',
        'A fixed-duration date shift exchanges hot days at both boundaries; extending duration adds '
        'days at the ending boundary. The two effects therefore depend on the local distribution of '
        'hot days and can offset. In Mediterranean South, their signs opposed each other in a '
        f'location-weighted mean {100*opposing:.1f}% of model-pair comparisons. Net exposure differences '
        'can consequently be smaller than either pathway suggests, and a single timing-error statistic '
        'cannot summarize this exposure consequence.']
    # Put the mechanism beside the historical exposure evidence, before future projections.
    historical='3.4. Historical heat exposure distinguishes timing skill from application skill'
    index=next(i for i,(h,_) in enumerate(article['sections']) if h==historical)
    old_paragraphs=article['sections'][index][1]
    full_validation=old_paragraphs[1:]
    article['sections'][index]=['3.4. How stage timing and duration shape historical heat exposure',
        [old_paragraphs[0],*new_results,
         'Recorded-window validation did not show a consistent exposure advantage from improved timing '
         'accuracy across spatial, later-year and source-balanced comparisons (Figs. S12 and S16). '
         'Full paired errors and their intervals are retained in Section S20.']]
    conclusion=next(p for h,p in article['sections'] if h=='5. Conclusions')
    conclusion[0]=(
        'Under identical weather, differences in flowering date and flowering-to-milk duration changed '
        'heat exposure through distinct pathways that could partly offset one another. Their relative '
        'importance differed among European environments: duration effects were larger in Mediterranean '
        'South, while date effects were larger across all retained locations. Uncertainty in exposure '
        'therefore requires explicit evaluation of the position and duration of sensitive windows. '
        'Recorded-window validation and the source-specific meanings of stage dates qualify how these '
        'conditional prediction differences should be interpreted.')
    article['revision_evidence']['4'].extend(['timing_exposure/verification.json',
        'timing_exposure/contribution_summary.csv','timing_exposure/controlled_sensitivity.csv'])
    supplement['sections'].append(['S20. Stage timing, duration and fixed-weather exposure accounting',[
        'Let E(s,d) denote fractional days with daily Tmax at or above a specified threshold during '
        'the interval from flowering date s to s+d. For two windows (s0,d0) and (s1,d1), the date '
        'contribution is one half of [E(s1,d0)−E(s0,d0)]+[E(s1,d1)−E(s0,d1)]. The duration contribution '
        'is one half of [E(s0,d1)−E(s0,d0)]+[E(s1,d1)−E(s1,d0)]. Their signed sum equals '
        'E(s1,d1)−E(s0,d0) exactly. This averages the two orders of changing date and duration, '
        'splitting their interaction symmetrically without selecting a single reference model.',
        'All ten pairs of five spatial-test model structures are evaluated on the common historical '
        'cohort. The four-model sensitivity drops pairs involving linear thermal on identical sequence '
        'support. Recorded-window calculations separately compare each simulated window with its '
        'paired recorded window, pooling both sources under identical date treatment. All four '
        'counterfactual windows must have positive duration and lie within the archived 367-day '
        'weather sequence; dates are never clipped or imputed. The recorded flowering criterion '
        'retains its source-specific biological meaning and does not establish female silking.',
        'Absolute component magnitudes and their sign opposition are averaged across comparisons '
        'within sequence, across sequences within observation location, and equally across locations. '
        'Pointwise 95% intervals resample complete weather cells 2,000 times after location aggregation. '
        'They condition on saved fitted models and forcing. Separate component intervals do not test '
        'the difference between components. Absolute magnitudes can oppose in the signed total and '
        'must not be interpreted as variance fractions, probabilities or independent uncertainty sources.',
        'The controlled experiment independently adds −10, −5, 0, 5 or 10 days to recorded flowering '
        'date and duration. One matched spatial recorded-window cohort supports all 25 combinations. '
        'Outputs include signed and absolute exposure changes at 25, 30 and 35 °C. The illustrative '
        'Mediterranean South sequence is selected by proximity to median recorded exposure, then '
        'median duration, then identifier, without selecting on sensitivity magnitude. Fig. 11 shows '
        'the primary 30 °C results; Fig. S18 separates recorded-window error contributions. '
        'Row-level contributions, exclusion counts, the exact perturbation design and source/output '
        'hashes are archived under timing_exposure. These are conditional sensitivities, not future '
        'validation, tissue heat stress, yield loss or adaptation effects.',
        *full_validation]])
    supplement['figure_stems'].append('figs18')
    article['plain_language_summary']=(
        'Maize heat exposure depends on when flowering occurs and how long sensitive stages last. '
        'Two models can therefore assign different hot days to the same crop even when they use '
        'identical weather. We compared contrasting stage-prediction models using European observations '
        'and separated the exposure effects of flowering-date shifts from changes in the time from '
        'flowering to the milk stage. Their relative importance differed by region. Duration differences '
        'had larger effects in Mediterranean South, while date shifts had larger effects across all '
        'retained locations. The two effects sometimes offset each other. Controlled changes to recorded '
        'windows illustrated how an extended period adds hot days and a shifted period exchanges days '
        'at its two ends. Future simulations projected higher heat exposure and consistently identified '
        'Mediterranean South as the leading absolute hotspot, although exposure increases varied. '
        'These findings support checking both stage timing and duration when interpreting climate-impact '
        'assessments. The calculations describe air-temperature exposure during growth stages and do '
        'not estimate crop injury or yield loss.')
    article,supplement=_renumber(article),_renumber(supplement)
    article['figure_stems']=[f'fig{i}' for i in range(1,12)]
    return article,supplement
