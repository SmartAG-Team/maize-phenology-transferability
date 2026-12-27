"""Select a concise reading copy around paired model effects and heat exposure."""
from copy import deepcopy
from pathlib import Path
import json
import re
import shutil

import pandas as pd

from publication.cross_references import REFERENCE
from .figures import EVIDENCE,PUBLICATION,ROOT

SECTION_MAP={1:[1],2:[1],3:[2],4:[3],5:[3],6:[4],7:[12],8:[9],9:[1],
    10:[5],11:[10],12:[5],13:[6],14:[6],15:[8],16:[5],17:[11],18:[7],
    19:[7],20:[9],21:[3],22:[5,6,7],23:[10,11],24:[8]}
HEADINGS={
    1:'S1. Sources, native targets and quality control',
    2:'S2. Weather, environmental zones and validation groups',
    3:'S3. Models, fitting and observation likelihood',
    4:'S4. Estimands, paired inference and spatial sensitivity',
    5:'S5. Native-target restrictions and occupancy interpretation',
    6:'S6. Calibration controls and independent warm-domain validation',
    7:'S7. Source composition and calibration weighting',
    8:'S8. Recorded windows and paired phenology–exposure accuracy',
    9:'S9. Historical exposure and timing–duration accounting',
    10:'S10. Future forcing, support and finite-ensemble decomposition',
    11:'S11. Future calibration and ensemble sensitivity',
    12:'S12. Reproducibility and retained numerical evidence'}
ASSETS={'fig1':'fig1','fig2':'fig2','fig3':'fig3','fig5':'fig6',
    'figs1':'figs1','figs13':'figs3','figs10':'figs4','figs11':'figs5',
    'figs17':'figs7','figs24':'figs8','figs12':'figs9',
    'stat_regional_effects':'fig4','stat_accuracy_exposure':'fig5',
    'stat_future_heat':'fig7','stat_spatial_robustness':'figs2',
    'stat_source_composition':'figs6','stat_accounting':'figs10'}
REFERENCES=[
    'Romano, J.P., Wolf, M., 2005. Exact and approximate stepdown methods for multiple hypothesis testing. Journal of the American Statistical Association 100, 94–108. https://doi.org/10.1198/016214504000000539',
    'Yip, S., Ferro, C.A.T., Stephenson, D.B., Hawkins, E., 2011. A simple, coherent framework for partitioning uncertainty in climate predictions. Journal of Climate 24, 4634–4643. https://doi.org/10.1175/2011JCLI4085.1']
CSL=[dict(id='RomanoWolf2005',type='article-journal',title='Exact and approximate stepdown methods for multiple hypothesis testing',
    author=[dict(family='Romano',given='Joseph P.'),dict(family='Wolf',given='Michael')],
    issued={'date-parts':[[2005]]},**{'container-title':'Journal of the American Statistical Association'},
    volume='100',issue='469',page='94–108',DOI='10.1198/016214504000000539'),
    dict(id='Yip2011',type='article-journal',title='A simple, coherent framework for partitioning uncertainty in climate predictions',
    author=[dict(family='Yip',given='Stan'),dict(family='Ferro',given='Christopher A. T.'),
        dict(family='Stephenson',given='David B.'),dict(family='Hawkins',given='Ed')],
    issued={'date-parts':[[2011]]},**{'container-title':'Journal of Climate'},
    volume='24',issue='17',page='4634–4643',DOI='10.1175/2011JCLI4085.1')]


def _section_reference(match):
    text=match[1];old=[]
    for item in re.split(r'\s*(?:,|and)\s*',text):
        numbers=[int(x) for x in re.findall(r'\d+',item)]
        if not numbers:continue
        old.extend(range(numbers[0],numbers[-1]+1) if len(numbers)>1 else numbers)
    new=sorted({target for n in old for target in SECTION_MAP.get(n,[n])})
    return ('Section ' if len(new)==1 else 'Sections ')+' and '.join('S'+str(n) for n in new)


def clean_legacy(text):
    """Discard obsolete figure pointers; new citations are attached deliberately."""
    def figure(match):
        if match['kind'].startswith('Table'):return match[0]
        return 'the numerical archive'
    text=REFERENCE.sub(figure,text)
    text=re.sub(r'\bSections?\s+(S\d+(?:\s*(?:[–-]|,|and)\s*S?\d+)*)',_section_reference,text)
    return text


def _legacy_sections(content):
    return {int(re.match(r'S(\d+)',h)[1]):p for h,p in content['sections'] if re.match(r'S\d+\.',h)}


def _pick(sections,number,indices=None):
    values=sections[number] if indices is None else [sections[number][i] for i in indices]
    return [clean_legacy(p) for p in values]


def _one(frame,**keys):
    for name,value in keys.items():frame=frame[frame[name].eq(value)]
    if len(frame)!=1:raise ValueError(('Unique publication estimate required',keys,len(frame)))
    return frame.iloc[0]


def _gain(row,which='phenology'):
    value=row.phenology_gain_days if which=='phenology' else row.exposure_gain_days
    low=row.x_low if which=='phenology' else row.y_low
    high=row.x_high if which=='phenology' else row.y_high
    return f'{value:+.2f} d (95% interval {low:+.2f} to {high:+.2f} d)'


def integrate(article,supplement):
    """Apply the user's approved statistical questions and reading-copy selection."""
    from .regional_statistics import prepare as regional_prepare
    from .accuracy_exposure import prepare as accuracy_prepare
    from .heat_partition import prepare as heat_prepare
    from .concise_supplement_figures import prepare as concise_prepare
    regional_prepare();accuracy_prepare();heat_prepare();concise_prepare()
    old=deepcopy(supplement);s=_legacy_sections(old);sections=dict(article['sections'])
    effects=pd.read_csv(EVIDENCE/'regional_statistics/regional_effects.csv')
    interactions=pd.read_csv(EVIDENCE/'regional_statistics/regional_interactions.csv')
    joint=pd.read_csv(EVIDENCE/'accuracy_exposure/joint_means.csv')
    quadrants=pd.read_csv(EVIDENCE/'accuracy_exposure/quadrant_fractions.csv')
    heat=pd.read_csv(EVIDENCE/'heat_partition/factorial_components.csv')
    primary=_one(heat,role='primary_four_expanded',scenario='ssp585',threshold_c=30,en_zone='all')
    common4=_one(heat,role='four_on_all_five_support',scenario='ssp585',threshold_c=30,en_zone='all')
    common5=_one(heat,role='all_five_on_common_support',scenario='ssp585',threshold_c=30,en_zone='all')
    linear=_one(interactions,method='weather_cell',en_zone='MDS',family='T',metric='start_d')
    duration=_one(interactions,method='weather_cell',en_zone='MDS',family='T',metric='duration_d')
    spatial=_one(joint,protocol='spatial',threshold_c=30,en_zone='all',family='residual_MLP',timing_metric='flowering')
    temporal=_one(joint,protocol='temporal_2011',threshold_c=30,en_zone='all',family='residual_MLP',timing_metric='flowering')
    both=_one(quadrants,protocol='spatial',threshold_c=30,en_zone='all',family='residual_MLP',
        timing_metric='flowering',quadrant='both_improve')
    opposed=_one(quadrants,protocol='spatial',threshold_c=30,en_zone='all',family='residual_MLP',
        timing_metric='flowering',quadrant='phenology_improves_exposure_worsens')

    # Keep the accepted opening and one accuracy sentence, emphasize inference and
    # ensemble dependence instead of repeating every regional mean.
    opening='. '.join(article['abstract'].split('. ')[:3])+'. '
    article['abstract']=(opening+
        'Paired regional contrasts, recorded-window comparisons and five climate models linked '
        'prediction differences to historical and future heat exposure. '
        'Across harmonized outputs, mean absolute error was 6.70–9.52 d in spatial and '
        '7.14–9.59 d in later-year validation. '
        f'The linear-minus-beta flowering contrast was {abs(linear.value):.2f} d more negative in '
        f'Mediterranean South than Atlantic Central (simultaneous 95% interval '
        f'{abs(linear.high):.2f}–{abs(linear.low):.2f} d), remaining clear under spatial-block resampling. '
        'Historical ≥30 °C exposure ranged from 9.54 to 19.25 d across models in Mediterranean South. '
        'Improved flowering accuracy did not consistently improve exposure accuracy. '
        'Across four models, ≥30 °C exposure increased by 3.84–4.29 d under SSP5-8.5 in '
        '2041–2060 relative to 1995–2014. '
        f'On identical locations, including linear thermal changed the phenology-model share '
        f'of European exposure-change spread from {100*common4.phenology_share:.1f}% to '
        f'{100*common5.phenology_share:.1f}%. Mediterranean South remained the leading absolute '
        'exposure hotspot. Regional consequences and attribution of projection spread therefore '
        'depend on model choice, even when the leading hotspot is stable.')

    # Remove methods for results no longer in the reading copy, preserving the
    # exact editable-equation definitions used by the existing renderer.
    for heading,paragraphs in article['sections']:
        if heading.startswith(('1.','2.')):
            paragraphs[:]=[clean_legacy(p) for p in paragraphs]
    sections['2.1. Overall workflow'][0]=sections['2.1. Overall workflow'][0].replace('the numerical archive','Fig. 1')
    sections['2.2. Phenological observations and stage conversion'][1]+=' Source coverage is shown in Fig. 2.'
    intro=sections['1. Introduction']
    intro[-1]=('The objectives were to (i) compare overall prediction accuracy, '
        '(ii) estimate regional differences in flowering timing and flowering-to-milk duration, '
        '(iii) test whether improved phenology accuracy also improves recorded-window heat '
        'exposure estimates, and (iv) distinguish phenology-model, climate-model and interaction '
        'contributions to future exposure spread. All comparisons preserve native target '
        'qualifications and explicitly matched support.')
    model=sections['2.4. Phenological models']
    model[0]=model[0].replace('the numerical archive','Section S3')
    methods=sections['2.7. Performance indicators and analysis']
    methods[:]=methods[:3]+[
        'Overall accuracy gives each scored record equal weight and uses identical finite records '
        'across all five models. Paired whole-weather-cell bootstrap intervals retain repeated '
        'years and stages together. Window-based analyses first average sequences within '
        'source-specific observation location and then give locations equal weight. These '
        'estimands describe the observed record mixture and represented locations, respectively, '
        'rather than European crop area (Section S4).',
        'Regional model-minus-beta effects use 4,000 shared positive weather-cell multiplier draws. '
        'Simultaneous 95% bands cover 120 declared regional model/outcome contrasts. A second '
        'family of 108 direct interactions subtracts each Atlantic Central model effect from '
        'its counterpart in another region. Sensitivities retain whole cells within 50 and '
        '100 km spatial blocks at two grid origins. Intervals condition on saved fits and '
        'regional observation composition; they do not include refitting uncertainty '
        '(Romano and Wolf, 2005; Section S4).',
        'The phenology–exposure analysis uses identical recorded flowering and milk windows '
        'across models and outcomes. Positive gains are beta absolute error minus comparison-model '
        'absolute error for flowering date, duration or ≥30 °C exposure. Shared weather-cell '
        'bootstrap draws provide pointwise intervals for equal-location joint means and '
        'fractions of locations with concordant or opposing gains. Exact ties remain separate '
        '(Section S8).']
    sections['2.8. Weather-exposure assessment'][:]=[
        'Historical exposure integrates fractional days with daily Tmax ≥30 °C between each '
        'predicted flowering-proxy (R1-labelled) and milk (R3-labelled) arrival. All five models '
        'use identical daily weather and common positive finite windows; 25 and 35 °C are '
        'threshold sensitivities. Sequences are averaged within location before equal-location '
        'regional summaries (Section S9).',
        'Recorded-window exposure uses the same integral between the two recorded dates and '
        'the same weather. These dates retain their source-specific meanings rather than '
        'establishing identical biological onsets. Symmetric fixed-weather accounting separates '
        'the exposure contributions of changing flowering date and changing duration. Signed '
        'contributions add exactly to the window exposure difference; their absolute magnitudes '
        'are not variance shares (Sections S8–S9).']
    sections['2.9. SSP climate projections and model-component diagnostics'][:]=[
        'Five NASA NEX-GDDP-CMIP6 climate models drive 1995–2014 and 2041–2060 simulations '
        'under SSP2-4.5 and SSP5-8.5 (Thrasher et al., 2022). Sowing, fitted phenology parameters '
        'and historical reference-climate predictors remain fixed. Period means are calculated '
        'separately and differenced within GCM, location and phenology model; years are not '
        'paired across periods. The primary four-model heat cohort retains 4,279 locations; '
        'all-five comparisons retain the same 4,030 complete locations (Section S10).',
        'For each region and SSP, an exact crossed decomposition partitions variation in the '
        'GCM × phenology-model matrix of mean exposure changes into climate-model, '
        'phenology-model and interaction sums of squares. Absolute ensemble standard '
        'deviation in days accompanies component shares. Composition sensitivities compare '
        'four and five models on identical locations, separately from expanded four-model '
        'support. These are properties of the tested finite ensemble, whose members share '
        'components, and are not probabilistic total uncertainty estimates '
        '(Yip et al., 2011; Sections S10–S11).']

    overview=sections['3.1. Overall accuracy and regional model rankings'][0]
    timing=sections['3.2. Regional differences in flowering timing and duration'][0]
    timing=timing.replace('ranges from','ranges from')
    history=sections['3.3. Model choice changes historical heat exposure']
    future=sections['3.4. Model choice changes future exposure magnitude more than the leading hotspot']
    results=[['3. Results',[]],
        ['3.1. Overall phenology accuracy',[
            overview,
            'Model rankings describe the retained source and stage mixtures; native-target '
            'restrictions, independent warm-domain validation and source-weight calibration '
            'checks are reported concisely in Sections S5–S7.']],
        ['3.2. Regional differences in flowering timing and duration',[
            timing,
            f'Direct interactions confirmed regional variation in model effects. The linear-minus-beta '
            f'flowering contrast in Mediterranean South minus that in Atlantic Central was '
            f'{linear.value:.2f} d (simultaneous 95% interval {linear.low:.2f} to {linear.high:.2f} d); '
            f'the duration interaction was {duration.value:.2f} d '
            f'({duration.low:.2f} to {duration.high:.2f} d). Both retained their direction and '
            'interval exclusion of zero under 50 and 100 km blocks at both origins (Fig. S2). '
            'Some smaller contrasts were less robust: the MLP duration interaction included '
            'zero under spatial-block resampling. Regional differences therefore remained '
            'clear for the large linear contrast, while evidence for some learned-model '
            'differences depended on spatial dependence assumptions.']],
        ['3.3. Phenology accuracy gains do not consistently improve exposure accuracy',[
            f'The paired comparison retained 22,887 spatial recorded windows at '
            f'{int(spatial.observation_locations):,} observation locations. MLP improved mean '
            f'flowering-date absolute error relative to beta by {_gain(spatial)}; its exposure '
            f'gain was only {_gain(spatial,"exposure")} (Fig. 5). In later-year validation, '
            f'the corresponding flowering gain was {_gain(temporal)}, while exposure gain '
            f'was {_gain(temporal,"exposure")}. Positive flowering gains could therefore '
            'coexist with a small worsening of exposure error.',
            f'Among spatial locations, {100*both.fraction:.1f}% '
            f'(95% interval {100*both.low:.1f}–{100*both.high:.1f}%) had both flowering and '
            f'exposure improvements, whereas {100*opposed.fraction:.1f}% '
            f'({100*opposed.low:.1f}–{100*opposed.high:.1f}%) had improved flowering but worse '
            'exposure. Exact exposure ties were retained separately. These location-level '
            'patterns and modest mean exposure gains describe conditional agreement with '
            'the recorded windows; they do not establish a causal effect of improved timing '
            'or validate identical native flowering onsets. Absolute window and exposure '
            'errors are retained in Section S8.']],
        ['3.4. Model choice changes historical heat exposure',[
            history[0].replace('Fig. 5','Fig. 6'),history[1],
            'Timing and duration contributed differently to exposure disagreement under '
            'identical weather. In Mediterranean South, mean absolute duration and date '
            'contributions were 3.71 and 1.99 d, respectively, versus 0.55 and 0.65 d '
            'across all retained locations (Fig. S10). Excluding linear on the same sequences '
            'retained the larger southern duration contribution (1.48 versus 1.07 d). '
            'Signed effects could offset, so these magnitudes are neither additive variance '
            'shares nor measured crop injury.']],
        ['3.5. Future exposure and attribution depend on ensemble composition',[
            future[0].split(' These paired')[0],
            f'In the four-model ensemble at ≥30 °C, GCM choice accounted for '
            f'{100*primary.gcm_share:.1f}% of the crossed European exposure-change sum of '
            f'squares under SSP5-8.5, versus {100*primary.phenology_share:.1f}% for phenology '
            f'and {100*primary.interaction_share:.1f}% for their interaction. Absolute ensemble '
            f'standard deviation was {primary.ensemble_sd_d:.2f} d. GCM choice also supplied '
            'the largest component in every represented region under both SSPs.',
            f'That attribution changed when ensemble membership changed. On the identical '
            f'4,030 locations, adding linear thermal increased the phenology share from '
            f'{100*common4.phenology_share:.1f}% to {100*common5.phenology_share:.1f}% and '
            f'ensemble standard deviation from {common4.ensemble_sd_d:.2f} to '
            f'{common5.ensemble_sd_d:.2f} d (Fig. 7c). The comparison separates model '
            'composition from geographic support. Dominance was also threshold dependent '
            '(Section S11). These shares characterize the tested ensembles, not independent '
            'random samples of possible models.',
            'Mediterranean South nevertheless retained the highest future absolute exposure '
            'in all twenty four-model–GCM combinations under each SSP (Fig. 7b). Its '
            'SSP5-8.5 four-model regional means ranged from 20.30 to 22.98 d. The region '
            'with the largest increase varied among combinations. Thus, the leading '
            'absolute hotspot was more stable than magnitudes and attribution of ensemble spread.']]]
    discussion=[['4. Discussion',[]],
        ['4.1. Prediction skill and exposure skill answer different questions',[
            'The paired results demonstrate why flowering-date accuracy alone is insufficient '
            'for evaluating an exposure application. A window can gain accuracy at one '
            'boundary while losing accuracy in duration or in its overlap with hot days. '
            'The small mean exposure gains and their changing direction across validation '
            'settings support evaluating the recorded windows and exposure errors together. '
            'They do not imply that timing skill is generally irrelevant.',
            'Native dated events and occupancy assessments constrain different features of '
            'development. Interval widening can improve assessment compatibility without '
            'better boundary dates. Retained native-target and source-weight sensitivities '
            'therefore remain necessary qualifications of the pooled accuracy comparison. '
            'The independent warm-domain test further limits extrapolation of small '
            'historical advantages (Wallach et al., 2021; Roberts et al., 2017).']],
        ['4.2. Regional contrasts and ensemble membership shape impact assessments',[
            'Direct regional interactions compare paired model effects across the observed '
            'regional mixtures. They do not separate climate, source or stage composition '
            'from intrinsic regional effects. The '
            'largest linear contrasts persisted under neighboring-cell resampling, '
            'whereas several smaller learned-model effects depended on the spatial '
            'resampling assumptions. Their practical exposure consequences still depend '
            'on which hot days overlap the two boundaries.',
            'Attribution of future spread was particularly sensitive to ensemble membership. '
            'Climate forcing dominated the tested four-model ≥30 °C ensemble, but including '
            'linear thermal on identical locations made phenology choice dominant. This '
            'explains why the composition and support of a crop-model ensemble must accompany '
            'claims about its leading uncertainty source. Shared beta components in RF '
            'and MLP further limit independent structural information '
            '(Bassu et al., 2014; Wang et al., 2017; Yip et al., 2011).']],
        ['4.3. Robust geographic findings and limits of inference',[
            'The persistent southern absolute hotspot coexists with uncertainty in exposure '
            'magnitudes and in the region with the largest increase. All projections retain '
            'fixed sowing, fitted phenology parameters and historical reference-climate '
            'predictors; they do not estimate management adaptation. Complete-window support '
            'and source-specific target meanings qualify transfer to the less densely '
            'observed southern environments.',
            'Confidence intervals condition on the saved fits and observation mixtures. '
            'Spatial blocks test sensitivity to neighboring-cell dependence but do not '
            'estimate a universal independence distance. Ensemble sums of squares describe '
            'the selected models and GCMs, rather than probabilities of total uncertainty. '
            'Yield effects remain unquantified because the analysis contains neither '
            'matched yield observations nor a validated yield-response model.']]]
    start=next(i for i,(h,p) in enumerate(article['sections']) if h=='3. Results')
    end=next(i for i,(h,p) in enumerate(article['sections']) if h=='5. Conclusions')
    article['sections'][start:end]=results+discussion
    conclusions=next(p for h,p in article['sections'] if h=='5. Conclusions')
    conclusions[:]=[
        'Phenology model choice changes regional flowering dates, stage duration and '
        'heat-exposure estimates. Large regional contrasts remained under simultaneous '
        'inference and spatial-block sensitivities, while some smaller effects were less '
        'certain. Better flowering accuracy did not consistently improve recorded-window '
        'exposure accuracy, supporting joint evaluation of dates, duration and exposure.',
        'The leading future absolute hotspot was stable across the four-model climate '
        'ensemble, but attribution of projected exposure spread changed substantially '
        'when linear thermal was included on identical locations. Climate-impact reports '
        'should state ensemble membership, common support and regional effects alongside '
        'prediction accuracy and exposure changes.']
    article['key_points']=[
        'Regional phenology-model contrasts persist under paired inference, while smaller effects depend on spatial assumptions.',
        'Improved flowering-date accuracy does not consistently improve recorded-window heat-exposure accuracy.',
        'The southern exposure hotspot is stable, but attribution of future spread depends strongly on ensemble membership.']
    article['plain_language_summary']=(
        'Maize models can predict different flowering dates and different lengths of grain '
        'development, changing which hot days fall within sensitive periods. We compared '
        'five models using European observations and tested regional differences while '
        'keeping repeated observations together. Large differences persisted when nearby '
        'locations were grouped into larger spatial blocks, while some smaller differences '
        'were uncertain. A more accurate flowering prediction did not always give a more '
        'accurate estimate of heat exposure. Future simulations consistently identified '
        'southern Mediterranean locations as the leading absolute exposure hotspot. '
        'However, whether crop-model choice or climate-model choice explained more of '
        'the projected spread depended strongly on which crop models were included, '
        'even when exactly the same locations were compared. These findings support '
        'reporting regional consequences and ensemble membership alongside average '
        'accuracy. The exposure indicators do not estimate yield loss.')
    for h,p in article['sections']:
        if h=='Key Points':p[:]=article['key_points']
        elif h=='Plain Language Summary':p[:]=[article['plain_language_summary']]

    # Consolidate validity checks, removing repeated former-main results and
    # tangential late-stage and uniform-temperature stories from both copies.
    supplemental={
        1:[*_pick(s,1,[0,1,2,5]),*_pick(s,2,[1,2,4]),*_pick(s,9),
            'Fig. S1 summarizes native observation operators and harmonization.'],
        2:[*_pick(s,3,[1,2,4,5,6]),
            'Table S4 defines the ten represented environmental-zone codes used in the figures.'],
        3:['The five fitted structures and calibration settings are defined by Eqs. S1–S6 and Table S3.',
            *_pick(s,4,[2,3,4,5,6,7,8]),*_pick(s,5)],
        4:[*_pick(s,6,[0,1,2,3,4,5]),
            'For regional effects, each historical sequence supplies the same four model-minus-beta '
            'differences in flowering date, duration and exposure. Sequence means are calculated '
            'within observation location. Each region then gives its locations equal weight. '
            'All 4,000 shared Exp(1) multiplier draws keep years, sources and all model/outcome '
            'differences in a weather cell together. The 120 contrasts form one simultaneous '
            'family; direct differences against Atlantic Central form a separate family of '
            '108 interactions.',
            'For each family, bootstrap standard deviations s define the standardized deviations '
            '(bootstrap estimate − point estimate)/s. The 95th percentile of the maximum absolute '
            'deviation across the family gives q; the simultaneous band is point estimate ± q s. '
            'A constant contrast is recorded as degenerate. This single-step max-deviation '
            'construction preserves the shared dependence in resampling; no unadjusted '
            'collection of regional p-values is used (Romano and Wolf, 2005).',
            'The spatial sensitivity assigns each whole weather cell by its observation-coordinate '
            'centroid to a 50 or 100 km EPSG:3035 grid. Both zero offset and half-cell diagonal '
            'offset are tested. Point estimates remain identical; intervals use the resulting '
            'shared block multipliers. These are dependence sensitivities, not estimated '
            'independence ranges. Fig. S2 shows the southern-versus-Atlantic interactions; '
            'all regional estimates and block counts are in the numerical evidence.'],
        5:[*_pick(s,16),
            'Fig. S3 reports native-target restrictions. For the finite nonterminal spatial '
            'assessment subset, MLP reduced MAE by 0.360 d; interval positioning contributed '
            '−0.171 d and widening −0.189 d (52.4% of the reduction). Later-year positioning '
            'worsened while widening partly offset it. These decomposition subsets exclude '
            'terminal or right-censored intervals and differ from primary assessment scoring '
            '(Eqs. S7–S8).'],
        6:[*_pick(s,13),*_pick(s,14),
            'Fig. S4 retains calibration-range/calendar controls; Fig. S5 reports independent '
            'warm-domain validation. The expanded beta search selected interior curvature '
            'values but did not improve equal-record spatial-test MAE. In the directly warm '
            'holdout, the MLP-minus-beta interval spanned zero despite complete predictions. '
            'This observed-weather test does not establish accuracy under future counterfactual weather.'],
        7:[*_pick(s,18),*_pick(s,19),
            'Fig. S6 combines timing and exposure contrasts across evaluation compositions. '
            'Fig. S7 retains genuine source-weight refits, distinguishing a changed fitting '
            'objective from post-fit reweighting. Common supported stage–zone strata exclude '
            'Mediterranean environments; those sensitivities therefore do not independently '
            'validate native southern endpoints.'],
        8:[*_pick(s,15),*_pick(s,24),
            'Fig. S8 reports absolute flowering, milk and duration discrepancies; Fig. S9 '
            'reports absolute exposure MAE and bias. The new paired analysis keeps identical '
            'finite recorded windows and all five model predictions within each protocol '
            'and threshold. A location averages its sequence-level beta-minus-model '
            'absolute-error gains, separately for flowering, duration and exposure.',
            'The same 4,000 whole-weather-cell bootstrap draws estimate both axes, each '
            'model and the location fractions. Strictly positive/negative gains define four '
            'quadrants; exact ties on either axis remain separate categories, and all nine '
            'categories sum to one. Pointwise intervals and valid-draw counts are reported '
            'for each regional population; they do not adjust across all displayed regions '
            'and are not posterior probabilities. Regional observation support remains '
            'uneven and sparse southern groups do not establish transfer to all southern environments.'],
        9:[*_pick(s,8),*_pick(s,20,[0,1,2]),
            'Fig. S10 contrasts model-disagreement contributions with spatial and later-year '
            'recorded-window contributions. Their populations differ. The full model-pair '
            'and without-linear contributions remain in the plotting workbook; the '
            'without-linear calculation retains identical sequences. Absolute component '
            'magnitudes can offset in the signed total and are not independent variance shares.'],
        10:[*_pick(s,11,[0,1]),
            'Each 367-day planting window includes next-year weather. Historical and future '
            '20-year means are formed independently, then differenced within GCM/location/model. '
            'Heat exposure requires finite flowering and milk arrivals, not resolved maturity. '
            'There are 4,030 all-five-complete and 4,279 four-model-complete locations; '
            'unresolved windows stay missing and never receive zero exposure. Each location '
            'and GCM receives equal weight. These estimates describe represented locations, '
            'not crop-area-weighted European exposure.',
            'Regional averaging precedes the crossed decomposition. For the resulting GCM × '
            'phenology matrix, subtract the grand mean and each factor mean to obtain the '
            'interaction. The climate, phenology and interaction sums of squares add exactly '
            'to total ensemble sum of squares. Each share divides by that total; absolute '
            'ensemble standard deviation is the square root of total sum of squares divided '
            'by the number of GCM–phenology combinations. Component standard deviations '
            'combine in squares, rather than by addition (Yip et al., 2011).',
            'A constant matrix has zero absolute spread and undefined shares, explicitly '
            'flagged in the data. RF and MLP share the calibrated beta backbone; model '
            'identity is not an independent random draw. No independent-model ANOVA '
            'p-values, internal-variability ensembles, parameter refitting or management '
            'adaptation are represented.'],
        11:[
            'Composition comparisons retain the identical 4,030 all-five-complete locations '
            'for four and five models. A separate comparison evaluates four models on '
            '4,030 versus 4,279 locations, isolating geographic expansion. Results at '
            '25 and 35 °C remain in the numerical tables; attribution can change with '
            'threshold as well as membership.',
            clean_legacy(s[23][4]),
            'Expanded-beta calibration changes the heat-exposure increment despite its '
            'poorer historical equal-record MAE. This sensitivity retains the original '
            'sowing dates, daily forcing and matched 4,279-site heat support; original '
            'fits remain unchanged. Together with the finite-ensemble comparisons, it '
            'qualifies attributing projection spread to a single fitted response.'],
        12:[*_pick(s,7),
            'The regional_statistics, accuracy_exposure and heat_partition modules reconstruct '
            'the new analyses from frozen predictions; concise_supplement_figures selects '
            'source-bound plotting rows. Numerical evidence, all evaluated thresholds, '
            'support counts, seeds and source/output hashes remain in the data and code '
            'packages. Removed reading-copy figures and repetitive results are indexed '
            'in publication/pruning_manifest.json; the preceding reading copies are '
            'preserved in outputs/statistical_revision_20261110/before_statistics.zip.']}
    # Some retained paragraphs were standalone pointers to earlier figures or
    # duplicate the retained cohort/operator descriptions; omit those sentences.
    for number,paragraphs in supplemental.items():
        supplemental[number]=[p for p in paragraphs if not re.match(r'^The (?:five model structures|original all-output)',p)]
    equations=next((deepcopy(p) for h,p in old['sections'] if h=='Supplementary equations'),None)
    supplement['sections']=[[HEADINGS[n],supplemental[n]] for n in range(1,13)]
    if equations:supplement['sections'].insert(3,['Supplementary equations',equations])
    old_table_sections={t['after_section']:t for t in old.get('tables',[])}
    for table in supplement.get('tables',[]):
        old_number=int(re.match(r'S(\d+)',table['after_section'])[1])
        table['after_section']=HEADINGS[SECTION_MAP[old_number][0]]
    zones=pd.read_csv(ROOT/'data/other/environmental_zones/zone_catalog.csv')
    names=dict(zip(zones.en_zone,zones.en_zone_name))
    from .model_choice import ZONES
    supplement.setdefault('tables',[]).append(dict(
        caption='Table S4. Environmental-zone codes used in the regional comparisons. Names follow the published EnS v8 classification (Metzger, 2018).',
        headers=['Code','Environmental zone'],rows=[[z,names[z]] for z in ZONES],after_section=HEADINGS[2]))
    article['figure_stems']=[f'fig{i}' for i in range(1,8)]
    supplement['figure_stems']=[f'figs{i}' for i in range(1,11)]
    article['figure_organization']=dict(main_story='Paired regional phenology effects, accuracy–exposure agreement, historical exposure, ensemble-dependent future spread',
        overall_accuracy='fig3',regional_stage_windows='fig4',accuracy_exposure='fig5',
        historical_heat_exposure='fig6',future_heat_exposure='fig7',
        spatial_sensitivity='figs2',consolidated_stage_windows='figs8',composition='figs6',accounting='figs10')
    article['statistical_references']=CSL
    available_references=set(article['references']+supplement['references']+REFERENCES)
    for c in [article,supplement]:
        text=' '.join(p for h,ps in c['sections'] for p in ps)+' '+str(c.get('tables',[]))
        used=[]
        for reference in available_references:
            surname=reference.split(',',1)[0].casefold()
            year=re.search(r'\b(?:19|20)\d{2}[a-z]?\b',reference)
            named=re.search(r'(?<!\w)'+re.escape(surname)+r'(?!\w)',text.casefold()) is not None
            if named and (year is None or 'n.d.' in reference or year[0] in text):used.append(reference)
        c['references']=sorted(used,key=str.casefold)
        c.pop('supplementary_citation_audit',None)
    article['revision_evidence']['4'].extend([
        'regional_statistics/verification.json','regional_statistics/regional_effects.csv',
        'regional_statistics/regional_interactions.csv','accuracy_exposure/verification.json',
        'accuracy_exposure/joint_means.csv','accuracy_exposure/quadrant_fractions.csv',
        'heat_partition/verification.json','heat_partition/factorial_components.csv'])
    manifest=dict(complete=True,main_figures=7,supplementary_figures=10,
        previous_main_figures=7,previous_supplementary_figures=24,
        retained_old_assets={k:v for k,v in ASSETS.items() if k.startswith('fig')},
        removed_old_supplementary_figures=[f'figs{i}' for i in range(1,25) if f'figs{i}' not in ASSETS],
        sections_consolidated=SECTION_MAP,
        removed_reading_results=['Repeated stage/local error maps and distributions',
            'Uniform-temperature/reference-MAT, maturity and VT–R6 response narratives',
            'Small controlled illustrative cohort and repeated former-main discussion'],
        safeguards_retained=['Native targets and interval operators','Calendar/curvature and warm-domain validity',
            'Source evaluation and fitting weights','Recorded-window absolute errors',
            'Spatial-block sensitivity','Missing endpoints, fixed support and calibration sensitivity'],
        full_numerical_evidence_preserved=True)
    (PUBLICATION/'pruning_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    from .main_result_visuals import integrate as design_main_results
    article,supplement=design_main_results(article,supplement)
    from .supplement_focus import integrate as focus_supplement
    article,supplement=focus_supplement(article,supplement)
    return article,supplement


def caption_for(text,stem,*,legacy=False):
    text=re.sub(r'^Fig\.\s*S?\d+\.\s*','',text)
    if legacy:
        text=clean_legacy(text)
        text=text.replace('the numerical archive defines the five models','Section S3 defines the five models')
    number=('S'+stem[4:]) if stem.startswith('figs') else stem[3:]
    return f'Fig. {number}. '+text.strip()+'\n'


def assemble_figures():
    """Preserve unabridged bundles before replacing/removing reading-copy assets."""
    from .regional_statistics import build_figure,build_sensitivity_figure
    from .accuracy_exposure import build_figure as accuracy_figure
    from .heat_partition import build_figure as future_figure
    from .concise_supplement_figures import build_all as concise_figures
    source=PUBLICATION/'figures';unabridged=PUBLICATION/'unabridged_figures'
    unabridged.mkdir(exist_ok=True)
    for path in list(source.iterdir()):
        if re.match(r'^figs?\d+(?:\.|_)',path.name):shutil.copy2(path,unabridged/path.name)
    build_figure();build_sensitivity_figure();accuracy_figure()
    # This builder binds its canonical export into the domain proof. Keep that
    # bundle in its own output directory while copying the numbered reading copy.
    future_figure();concise_figures()
    for old,new in ASSETS.items():
        base=(EVIDENCE/'heat_partition/publication/figures' if old=='stat_future_heat'
            else unabridged if old.startswith('fig') else source)
        for suffix in ['.png','.xlsx','_caption.txt','_verification.json']:
            data=(base/(old+suffix)).read_bytes()
            if suffix=='_caption.txt':data=caption_for(data.decode(),new,legacy=old.startswith('fig')).encode()
            (source/(new+suffix)).write_bytes(data)
    keep=set(ASSETS.values())|{'graphical_abstract'}
    archived=ROOT/'outputs/statistical_revision_20261110/superseded'
    archived.mkdir(parents=True,exist_ok=True)
    for path in list(source.iterdir()):
        match=re.match(r'^(figs?\d+|stat_[a-z_]+)(?:\.|_)',path.name)
        if match and match[1] not in keep:shutil.move(str(path),str(archived/path.name))
    from .supplement_focus import assemble_figures as focus_figures
    focus_figures()
    from .main_result_visuals import build_all as design_main_figures
    design_main_figures()
    return keep
