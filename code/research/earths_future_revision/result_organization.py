"""Follow model choice from accuracy and regional phenology to heat exposure."""
import re
import pandas as pd
from .timing_exposure import OUT
from .window_prediction_figure import prepare_scores
from .model_choice import prepare as prepare_model_choice, BASE, FAMILIES

# Numbers here are the current timing-extension numbering, before consolidation.
FIGURES={'fig1':'fig1','fig2':'fig2','fig3':'figs19','fig4':'fig3',
    'fig5':'figs20','fig6':'figs21','fig7':'fig5','fig8':'fig6',
    'fig9':'figs22','fig10':'figs23','fig11':'fig7','fig12':'figs24','fig13':'fig4'}
SUPPLEMENT_SECTIONS={3:'S21',5:'S22',6:'S22',9:'S23',10:'S23'}


def label(stem):
    return 'S'+stem[4:] if stem.startswith('figs') else stem[3:]


def rewrite(text):
    def one(match):
        if match[2]:return match[0]
        target=FIGURES.get('fig'+match[3])
        return match[1]+label(target) if target else match[0]
    text=re.sub(r'\b(Figs?\.\s*)(S?)(\d+)(?!\d)',one,text)
    sections={'3.1':'S22','3.2':'S22','3.3':'S22','3.4':'3.3','3.5':'S23','3.6':'3.4',
        '4.1':'4.2','4.2':'S22','4.3':'S22','4.4':'4.3','4.5':'S23','4.6':'S23'}
    text=re.sub(r'\bSection\s+([34]\.[1-6])(?!\d)',
        lambda m:'Section '+sections[m[1]],text)
    return text.replace('promoted to Section S22 in the main article','reported in Section S22')


def _walk(value):
    if isinstance(value,str):return rewrite(value)
    if isinstance(value,list):return [_walk(x) for x in value]
    if isinstance(value,dict):return {k:_walk(v) for k,v in value.items()}
    return value


def _section_reference(text):
    # Existing supplementary methods point to the new diagnostic sections; the
    # moved figures first appear sequentially after the existing S1–S18 series.
    def one(match):
        number=int(match[1])
        return 'Section '+SUPPLEMENT_SECTIONS[number] if number in SUPPLEMENT_SECTIONS else match[0]
    return re.sub(r'\bFig\.\s*(3|4|5|6|9|10)(?:[a-f](?:[–-][a-f])?)?(?!\d)',one,text)


def organize(article,supplement):
    scores=prepare_scores()
    choice=prepare_model_choice()
    means=choice['regional_means']
    spread=choice['regional_spread'].set_index(['en_zone','ensemble','metric'])
    overall=pd.read_csv(BASE/'analysis/day_overall.csv')
    overall=overall[overall.family.isin(FAMILIES)]
    regional_accuracy=pd.read_csv(BASE/'analysis/day_en.csv')
    regional_accuracy=regional_accuracy[regional_accuracy.protocol.eq('spatial')&
        regional_accuracy.metric.eq('mae_days')&regional_accuracy.family.isin(FAMILIES)]
    def accuracy_span(protocol):
        q=overall[overall.protocol.eq(protocol)&overall.metric.eq('mae_days')]
        return f'{q.value.min():.2f}–{q.value.max():.2f}'
    def score(protocol,family,metric='mae_days'):
        return float(overall[overall.protocol.eq(protocol)&overall.family.eq(family)&
            overall.metric.eq(metric)].iloc[0].value)
    def model_range(zone,metric,ensemble='all_five'):
        return float(spread.loc[(zone,ensemble,metric),'range_of_regional_means_d'])
    def mean_span(zone,metric,without_linear=False):
        q=means[means.en_zone.eq(zone)&means.family.isin(FAMILIES[1:] if without_linear else FAMILIES)]
        return f'{q[metric].min():.2f}–{q[metric].max():.2f}'
    beginning='. '.join(article['abstract'].split('. ')[:3])+'. '
    article['abstract']=(beginning+
        'Validation tested transfer across locations, years and warm seasons; five climate models supported future exposure estimates. '
        f'Across all harmonized outputs, mean absolute error (MAE) was {accuracy_span("spatial")} d in spatial '
        f'and {accuracy_span("temporal_2011")} d in later-year validation. '
        f'In Mediterranean South, regional mean flowering timing and flowering-to-milk duration spanned '
        f'{model_range("MDS","start_d"):.2f} and {model_range("MDS","duration_d"):.2f} d across models, '
        f'versus {model_range("ATC","start_d"):.2f} and {model_range("ATC","duration_d"):.2f} d in '
        f'Atlantic Central. Historical ≥30 °C exposure ranged {mean_span("MDS","hot_30_d")} d in '
        'Mediterranean South. '
        f'Excluding linear thermal reduced the timing and duration spans to '
        f'{model_range("MDS","start_d","without_linear"):.2f} and '
        f'{model_range("MDS","duration_d","without_linear"):.2f} d. '
        'Across four models, exposure to daily maxima ≥30 °C increased by 3.84–4.29 d under SSP5-8.5 '
        'in 2041–2060 relative to 1995–2014. Mediterranean South consistently had the highest future '
        'absolute exposure, while the region with the largest increase varied. '
        'Model choice therefore changes regional exposure magnitudes more than the leading hotspot, '
        'requiring joint evaluation of timing, duration and climate forcing.')
    sections=dict(article['sections'])
    history=sections['3.4. How stage timing and duration shape historical heat exposure']
    future=sections['3.6. Projected heat-exposure direction and the leading hotspot are more robust than magnitude']
    extras={h:p for h,p in article['sections'] if h.startswith(('3.1.','3.2.','3.3.','3.5.'))}
    discussions={h:p for h,p in article['sections'] if h.startswith('4.') and h!='4. Discussion'}
    def span(protocol,metric):
        q=scores[scores.protocol.eq(protocol)&scores.metric.eq(metric)]
        return f'{q.value.min():.2f}–{q.value.max():.2f}'
    phenomenology=[
        'Predictions of the two window boundaries and their difference were evaluated together on '
        '22,887 spatial and 7,593 later-year recorded stage pairs (Fig. 12). Across the five structures, '
        f'spatial mean absolute discrepancies were {span("spatial","flowering")} d for flowering dates, '
        f'{span("spatial","milk")} d for milk dates and {span("spatial","duration")} d for '
        'flowering-to-milk duration. These quantify disagreement with the recorded-window inputs '
        'used to assign heat exposure, rather than a ranking based on one model-minus-reference contrast.',
        f'In later-year validation, the corresponding ranges were {span("temporal_2011","flowering")}, '
        f'{span("temporal_2011","milk")} and {span("temporal_2011","duration")} d. Different validation '
        'populations contribute to these contrasts. A smaller discrepancy in one boundary does not '
        'necessarily give a more accurate duration because its error can reinforce or offset the other '
        'boundary error. Recorded dates retain their source-specific meanings, so these scores do not '
        'establish agreement with identical biological onsets. Overall phenology accuracy is reported '
        'in Fig. 4; observation-operator effects, local maps and calibration comparisons are in Section S22.']

    accuracy=[
        f'Across all seventeen harmonized outputs, pooled MAE ranged from {accuracy_span("random")} d '
        f'in grouped random validation, {accuracy_span("spatial")} d in spatial validation and '
        f'{accuracy_span("temporal_2011")} d in the later-year test (Fig. 4a–c). MLP had the lowest '
        f'random and spatial MAE ({score("random","residual_MLP"):.2f} and '
        f'{score("spatial","residual_MLP"):.2f} d), whereas Transformer had the lowest later-year '
        f'MAE ({score("temporal_2011","thermal_transformer"):.2f} d). Linear thermal had the highest '
        'MAE under all three designs. These record-weighted scores combine dated-event arrival '
        'errors with stage-assessment interval-compatibility errors on identical finite records '
        'across all five models; they do not represent errors against identical biological onsets.',
        'Accuracy differences also varied by region. MLP had the lowest spatial MAE in seven of the '
        'ten represented zones, but RF was lowest in Mediterranean South '
        '(8.35 d, versus 8.49 d for MLP and 8.73 d for beta), while Transformer was lowest in Nemoral '
        '(7.87 d) and Pannonian environments (6.63 d). These are descriptive regional rankings on '
        'the retained observation mixtures, rather than separate significance tests. All five '
        'models had negative later-year bias (−6.60 to −2.64 d; Fig. 4f). Detailed source, target, '
        'location and calibration sensitivities are retained in Sections S18–S19 and S22.']
    timing=[
        'Model choice changed both the position and length of the sensitive window under identical '
        'historical weather. Comparisons used the same 52,669 spatial-test sequences at 4,521 '
        'observation locations, averaging sequences within location before equal-location regional '
        f'means (Fig. 13). In Mediterranean South, mean flowering dates ranged from '
        f'{mean_span("MDS","start_d")} d after sowing and flowering-to-milk duration from '
        f'{mean_span("MDS","duration_d")} d. The corresponding spans across model means were '
        f'{model_range("MDS","start_d"):.2f} and {model_range("MDS","duration_d"):.2f} d. '
        'Flowering-date and duration spans were smaller in Atlantic Central '
        f'({model_range("ATC","start_d"):.2f} and {model_range("ATC","duration_d"):.2f} d), '
        'whereas Alpine South had a larger duration span '
        f'({model_range("ALS","duration_d"):.2f} d). Thus, the regions with large timing and duration '
        'differences were not identical.',
        'Linear thermal accounted for much of the southern contrast. Excluding it on identical '
        f'sequence support reduced the Mediterranean South flowering-date span to '
        f'{model_range("MDS","start_d","without_linear"):.2f} d and duration span to '
        f'{model_range("MDS","duration_d","without_linear"):.2f} d. Residual disagreement remained '
        'among beta, RF, MLP and Transformer. These spans are ranges of regional model means; '
        'the workbook separately retains mean within-sequence ranges, which are larger when '
        'differences offset across sequences. Recorded-window date and duration errors are '
        'reported separately in Section S24 and Fig. 12.']

    # Follow prediction differences into exposure on identical weather and support.
    contributions=pd.read_csv(OUT/'contribution_summary.csv')
    values=contributions[contributions.protocol.eq('model_spread')&contributions.threshold_c.eq(30)].set_index(
        ['ensemble','en_zone','metric']).value
    def effect(ensemble,zone,metric):return float(values.loc[(ensemble,zone,metric)])
    lead=(
        'The relative exposure effects of flowering-date and duration differences varied across regions '
        'under identical weather (Fig. 8). In Mediterranean South, mean absolute duration and date '
        f'contributions were {effect("all_five","MDS","abs_duration"):.2f} and '
        f'{effect("all_five","MDS","abs_timing"):.2f} d, respectively. Across all retained locations, '
        f'the ordering reversed: date contributions were {effect("all_five","all","abs_timing"):.2f} d '
        f'and duration contributions {effect("all_five","all","abs_duration"):.2f} d. Excluding linear '
        'thermal on identical sequence support retained the larger duration effect in Mediterranean '
        f'South ({effect("without_linear","MDS","abs_duration"):.2f} versus '
        f'{effect("without_linear","MDS","abs_timing"):.2f} d). These are magnitudes of conditional '
        'accounting effects, not additive variance shares.')
    mechanism=[history[0],
        f'Regional mean historical exposure at Tmax ≥30 °C ranged from '
        f'{mean_span("MDS","hot_30_d")} d across the five models in Mediterranean South and '
        f'{mean_span("MDN","hot_30_d")} d in Mediterranean North. Without linear thermal, '
        f'the Mediterranean South range narrowed to {mean_span("MDS","hot_30_d",True)} d on '
        'the same sequences. In Alpine South, a large duration span coincided with only '
        f'{mean_span("ALS","hot_30_d")} d of mean exposure across models. A long or uncertain '
        'window therefore did not by itself imply a large heat-exposure difference.',
        lead,*history[2:]]
    heat_future=[
        'On the four-model common cohort of 4,279 locations, the GCM-forced 1995–2014 baseline '
        'exposure ranged from 4.16 d for beta to 4.47 d for Transformer. Under SSP5-8.5, '
        '2041–2060 means were 8.09 d for MLP, 8.28 d for beta, 8.57 d for RF and 8.77 d for '
        'Transformer (Fig. 11a). The corresponding model-specific increases were 3.84, 4.11, '
        '4.26 and 4.29 d; under SSP2-4.5, increases ranged from 3.01 to 3.36 d. These paired '
        'period changes use the same locations, daily forcing products and fixed management '
        'within each model. The GCM baseline differs from the historical observation-sequence '
        'comparison in Section 3.4 and is not directly interchangeable with it.',
        'Model differences were more pronounced in the leading exposure region. In Mediterranean '
        'South, four-model baseline means ranged from 16.63 to 19.22 d and SSP5-8.5 future means '
        'from 20.30 to 22.98 d. Local and regional magnitudes therefore depended on phenology '
        'choice even when the European mean increments were relatively similar.',
        re.sub(r' At 35 °C.*$','',future[1]),
        'Future exposure direction and the leading absolute hotspot were therefore more consistent '
        'than exposure magnitude or the region with the largest increase. These projections remain '
        'conditional on predicted stage windows, fixed sowing and reference climate, and explicitly '
        'matched endpoint support. They describe air-temperature exposure rather than crop injury '
        'or yield loss. The four-model ensemble excludes linear thermal; requiring all five '
        'models retains 4,030 locations, so ensemble contrasts require matched support. '
        'Maturity, duration-response, ensemble-composition and calibration sensitivities '
        'are retained in Section S23.']
    new_results=[['3. Results',[]],
        ['3.1. Overall accuracy and regional model rankings',accuracy],
        ['3.2. Regional differences in flowering timing and duration',timing],
        ['3.3. Model choice changes historical heat exposure',mechanism],
        ['3.4. Model choice changes future exposure magnitude more than the leading hotspot',heat_future]]

    # Keep discussion organized around the same scientific questions. Original
    # detailed interpretations accompany their complete results in the supplement.
    new_discussion=[['4. Discussion',[]],
        ['4.1. Stage windows connect prediction uncertainty to heat exposure',[
            'The fixed-weather accounting explains why uncertainty in key-stage predictions changes '
            'heat exposure. Moving a window exchanges days at both boundaries; changing its duration '
            'adds or removes days at its end. Their relative effects depend on the local timing and '
            'persistence of hot weather. Duration effects were larger in Mediterranean South, whereas '
            'date effects were larger across all retained locations. Neither ordering represents a '
            'universal ranking of uncertainty sources.',
            'The two pathways can offset, so net exposure disagreement can conceal larger component '
            'effects. Conversely, an apparently similar timing discrepancy can have different exposure '
            'consequences in an intermittent heat spell and a persistently hot period. The controlled '
            'perturbations illustrate this conditional relationship; the Mediterranean South control '
            'cohort contains only 19 locations and does not establish a population-wide biological '
            'response. The indicators remain weather exposure, not measured heat injury or yield loss '
            '(Lizaso et al., 2018; Minoli et al., 2022; Kusmec and Schnable, 2024).']],
        ['4.2. Interpreting phenological agreement for exposure applications',[
            'The consolidated stage-window comparison reports the two boundary dates and duration '
            'together. It avoids treating a small advantage in one date score as sufficient evidence '
            'of reliable exposure estimates. Recorded event dates and stage assessments retain different '
            'biological meanings; agreement with recorded windows cannot remove uncertainty in those '
            'targets. DWD supplies the longer time record and C2D2 the broader geographic coverage, '
            'but combining them does not make all years and regions equally represented.',
            'Calibration, temperature-response shape and validation domain remain relevant to the '
            'stage predictions used in impact assessments (Wallach et al., 2021; Wang et al., 2017). '
            'Learned corrections can improve historical mappings without independently constraining '
            'their responses to warmer weather. The original warm-weather, target-definition and '
            'calibration diagnostics are therefore retained as supporting evidence, with their '
            'complete results and interpretation in Section S22.']],
        ['4.3. Consistent hotspots and conditional projection magnitudes',[
            discussions['4.4. Heat-exposure hotspots are more stable than the magnitude and ranking of increases'][0],
            'Agreement on the leading absolute hotspot can coexist with uncertain exposure increments. '
            'Changes in growing periods are consequential in climate-impact assessments, but their '
            'effects depend on assumptions about phenology, management and climate forcing '
            '(Minoli et al., 2022; Kusmec and Schnable, 2024). The present comparisons hold management '
            'and reference-climate inputs fixed and do not estimate adaptation benefits.',
            'Missing stage arrivals, shared model components and ensemble membership qualify the '
            'spread of projected responses. RF and MLP share the beta backbone, so their agreement '
            'is not independent structural evidence. Calibration and finite-ensemble sensitivity '
            'analyses help identify this dependence (Bassu et al., 2014; Maiorano et al., 2017; '
            'Wang et al., 2017), but neither ensemble ranges nor the conditional accounting effects '
            'are calibrated probabilities of total uncertainty. Detailed maturity and duration '
            'responses, support losses and predictor-policy diagnostics are in Section S23.']],
        ['4.4. Implications for yield assessment',[
            'The model-choice contrasts identify which hot days are assigned to a sensitive '
            'developmental window. They do not measure the resulting grain production. The '
            'present analysis contains neither yield observations matched to these windows '
            'nor a calibrated yield-response model, so the reported exposure differences '
            'cannot be converted into percentages of yield loss.',
            'A yield extension would need to test whether the alternative stage windows improve '
            'predictions of independent yield observations while accounting for other yield '
            'determinants. Until that relationship is evaluated, the supported application '
            'conclusion concerns uncertainty in exposure inputs to crop-impact assessment, '
            'rather than a ranking of predicted yield losses.']]]
    start=next(i for i,(h,_) in enumerate(article['sections']) if h=='3. Results')
    end=next(i for i,(h,_) in enumerate(article['sections']) if h=='5. Conclusions')
    article['sections']=article['sections'][:start]+new_results+new_discussion+article['sections'][end:]
    metrics=next(p for h,p in article['sections'] if h=='2.7. Performance indicators and analysis')
    metrics.append(
        'The consolidated key-stage comparison uses the same recorded flowering and milk pairs as '
        'exposure validation. Absolute discrepancies in each boundary and in their duration are '
        'averaged within observation location, followed by equal-location means and 2,000 '
        'weather-cell bootstrap resamples. These recorded-window targets retain the source-specific '
        'qualifications in Section 2.2.')
    metrics.append(
        'Regional model-choice comparisons use the identical historical exposure sequences '
        'under all five models. Flowering date is expressed in days after recorded sowing; '
        'because sowing is shared within sequence, between-model differences also equal '
        'calendar-date differences. Dates, flowering-to-milk durations and hot-day exposures '
        'are averaged within observation location before equal-location regional means. '
        'Ranges of regional model means are reported separately from means of within-sequence '
        'ranges. The sensitivity excluding linear thermal retains the same sequences and '
        'locations. These are descriptive comparisons conditional on the fitted models.')

    # Suppress early moved-figure citations in existing supplementary methods so
    # the supplementary numbering stays sequential without changing S1–S18.
    for h,p in supplement['sections']:
        for i,text in enumerate(p):p[i]=_section_reference(text)
    supplement['sections'].extend([
        ['S21. Model structures and validation context',[
            'The five model structures and their prediction components are retained in Fig. 3. '
            'The overall comparison across validation settings appears in the main text (Fig. 4). '
            'The recorded-window comparison is retained separately in Section S24.']],
        ['S22. Detailed phenology, observation and calibration diagnostics',[
            paragraph for heading,paragraphs in extras.items() if not heading.startswith('3.5.')
            for paragraph in [heading.removeprefix(heading.split(' ',1)[0]+' '),*paragraphs]]+
            [paragraph for heading,paragraphs in discussions.items()
             if heading.startswith(('4.1.','4.2.','4.3.'))
             for paragraph in [re.sub(r'^\d+\.\d+\.\s*','',heading),*paragraphs]]],
        ['S23. Projected maturity, duration and ensemble sensitivities',[
            *extras['3.5. Geographic support and ensemble composition alter projected phenology spread'],
            future[2],future[1],
            *discussions['4.5. Missing arrivals and ensemble membership change which projected response appears dominant'],
            *discussions['4.6. Reference-climate associations qualify counterfactual duration responses']]],
        ['S24. Agreement of key-stage dates and duration with recorded windows',phenomenology]])
    article,supplement=_walk(article),_walk(supplement)
    article['figure_stems']=[f'fig{i}' for i in range(1,8)]
    supplement['figure_stems']=[f'figs{i}' for i in range(1,25)]
    article['figure_organization']={'mapping':FIGURES,
        'main_story':'Model accuracy, regional flowering and duration differences, historical and future heat exposure',
        'overall_accuracy':'fig3','regional_stage_windows':'fig4',
        'historical_heat_exposure':'fig5','heat_mechanism':'fig6','future_heat_exposure':'fig7',
        'moved_MLP_minus_beta':'figs20','consolidated_stage_windows':'figs24'}
    article['key_points']=[
        'Model choice changes flowering timing and stage duration differently across European regions.',
        'Southern historical heat exposure varies strongly across models; linear thermal drives much of the contrast.',
        'Mediterranean South remains the leading future absolute exposure hotspot despite uncertain regional magnitudes.']
    article['plain_language_summary']=(
        'Different models can place maize flowering on different days and assign different lengths '
        'to grain development. Those choices determine which hot days fall within a sensitive '
        'period. We compared five models using European observations. The model with the smallest '
        'average timing error varied by validation design and region. Under the same historical '
        'weather, flowering dates and stage duration differed especially strongly among models '
        'in southern Europe. The linear thermal model accounted for much of this spread, but '
        'differences remained among the other four models. These choices changed estimated heat '
        'exposure. Future simulations projected more days reaching 30 °C during the '
        'flowering-to-milk period. Southern Mediterranean locations consistently had the highest '
        'future absolute exposure, while the estimated magnitude and the region with the largest '
        'increase depended on model choice. Evaluating both timing and duration helps distinguish '
        'consistent geographic patterns from sensitive numerical projections. These exposure '
        'indicators do not estimate crop injury or yield loss.')
    for heading,paragraphs in article['sections']:
        if heading=='Key Points':paragraphs[:]=article['key_points']
        elif heading=='Plain Language Summary':paragraphs[:]=[article['plain_language_summary']]
    conclusions=next(p for h,p in article['sections'] if h=='5. Conclusions')
    conclusions[:]=[
        'Phenology model choice affects both prediction accuracy and the sensitive windows used '
        'in climate-impact assessment. The most accurate model varied by validation design and '
        'region. Model differences in flowering timing and flowering-to-milk duration were '
        'region dependent, with linear thermal driving much of the large southern contrast '
        'and residual disagreement among the other four structures.',
        'These window differences changed historical and projected heat-exposure magnitudes. '
        'Under identical historical weather, timing and duration contributions varied by region '
        'and could offset. Under future daily forcing, Mediterranean South consistently retained '
        'the highest absolute exposure across the four-model climate ensemble, whereas exposure '
        'magnitudes and the region with the largest increase were less stable. Model assessment '
        'should therefore report accuracy, regional timing and duration differences, and their '
        'exposure consequences together. Quantitative yield effects require independent yield '
        'evidence beyond the present phenology and exposure analysis.']
    article['revision_evidence']['4'].extend(['timing_exposure/window_prediction_verification.json',
        'timing_exposure/window_prediction_scores.csv','model_choice/verification.json',
        'model_choice/regional_means.csv','model_choice/regional_spread.csv'])
    return article,supplement
