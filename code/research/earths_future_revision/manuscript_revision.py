"""Source-backed formal manuscript revision from the preserved preceding version."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import re
import shutil
from zipfile import ZipFile

import pandas as pd

from .figures import ROOT, EVIDENCE, PUBLICATION

PAPER = ROOT/'paper'
ARCHIVE = ROOT/'data/other/provenance/earths_future_revision_20261101/before_revision.zip'
REVISION = 'earths_future_revision_20261101'
TITLE = 'Uncertainty in predicting the timing of heat-sensitive maize growth stages across Europe'


def baseline(name):
    path = PUBLICATION/('original_'+name)
    if not path.exists():
        PUBLICATION.mkdir(parents=True,exist_ok=True)
        with ZipFile(ARCHIVE) as archive:
            path.write_bytes(archive.read('paper/'+name))
    return json.loads(path.read_text())


def dump(path, value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def one(frame, **criteria):
    for key,value in criteria.items(): frame=frame[frame[key].eq(value)]
    if len(frame)!=1:raise ValueError((criteria,len(frame)))
    return frame.iloc[0]


def build_content():
    article, supplement = baseline('article_content.json'), baseline('supplementary_content.json')
    observations = json.loads((EVIDENCE/'observations/summary.json').read_text())
    calibration = json.loads((EVIDENCE/'calibration/summary.json').read_text())
    climate = json.loads((EVIDENCE/'climate/summary.json').read_text())
    if not all(item['complete'] for item in [observations,calibration,climate]):
        raise ValueError('All numerical domains must finish before manuscript integration')
    source = pd.read_csv(EVIDENCE/'observations/paired_contrasts.csv')
    exposure_scores = pd.read_csv(EVIDENCE/'observations/native_exposure_scores.csv')
    exposure_paired = pd.read_csv(EVIDENCE/'observations/native_exposure_paired.csv')
    exposure_cohorts = {row['protocol']: row for row in observations['native_exposure_cohorts']}
    exposure_spatial, exposure_temporal = exposure_cohorts['spatial'], exposure_cohorts['temporal_2011']
    exposure_mae = {family: one(exposure_scores, protocol='spatial', family=family,
        metric='mae_days', threshold_c=30, outcome='native_window_exposure').value
        for family in ['T', 'nonlinear_T', 'residual_MLP']}
    exposure_gain = {protocol: one(exposure_paired, protocol=protocol, family='residual_MLP',
        metric='mae_days', threshold_c=30, outcome='native_window_exposure')
        for protocol in ['spatial', 'temporal_2011']}
    exposure_bias = one(exposure_paired, protocol='spatial', family='residual_MLP',
        metric='bias_days', threshold_c=30, outcome='native_window_exposure').value
    warm = pd.read_csv(EVIDENCE/'calibration/warm_weather/direct_warm/scores.csv')
    heat = pd.read_csv(EVIDENCE/'climate/heat_ensemble_responses.csv')
    beta = pd.read_csv(EVIDENCE/'climate/expanded_beta/timing_responses.csv')
    for content in [article,supplement]:
        content['title'] = TITLE if content is article else 'Supplementary material: '+TITLE
        content['revision'] = REVISION
        content['target_journal'] = "Earth's Future"
    article.pop('abstract_sections',None)
    article['abstract'] = (
        'Heat exposure during sensitive maize growth stages depends on flowering timing and stage duration, making climate-impact assessments that rely on model predictions subject to phenological uncertainty. '
        'Whether improved stage-timing predictions yield reliable heat-exposure estimates across historical and warmer climates remains unresolved. '
        'Using 220,281 observations from 22 European countries, we compared five model structures: linear and nonlinear thermal models, random forest and multilayer perceptron (MLP) timing corrections, and a weather-sequence Transformer. '
        'Tests across locations, years and warm seasons evaluated timing accuracy and transferability. '
        'Recorded flowering-to-milk windows supported historical exposure validation; five climate models drove future projections. '
        'MLP reduced spatial mean absolute error (MAE) in event dates by 0.51 d relative to beta thermal, but gains in warm seasons were uncertain. '
        'Differences in stage timing produced an average 11 d range in historical heat-exposure estimates across models in Mediterranean South. '
        'Across four models, SSP5-8.5 flowering-to-milk exposure to daily maxima ≥30 °C increased by 3.84–4.29 d in 2041–2060 relative to 1995–2014. '
        'Mediterranean South consistently had the highest future absolute exposure, although the region with the largest increase varied. '
        'Better historical timing therefore does not guarantee reliable heat-exposure predictions.')
    article['keywords']='maize phenology; developmental timing; prediction uncertainty; heat exposure; climate impacts; environmental transfer'
    article['running_title']='Predicting heat-sensitive stage timing'
    article['key_points']=[
        'Predicted flowering and grain-development dates define heat-exposure windows; better timing need not improve exposure estimates.',
        'Uncertain stage timing and incomplete arrivals affect projected exposure magnitudes and developmental durations.',
        'Mediterranean South remains the leading future absolute heat-exposure hotspot across phenology and climate models.']
    article['plain_language_summary']=(
        'The dates when maize flowers and develops grain determine which hot days occur during those periods. '
        'A model that predicts development dates more accurately may still give uncertain estimates of heat exposure. '
        'European observations were used to compare five models while preserving differences between recorded events and growth assessments. '
        'Additional tests examined warm seasons, temperature-response calibration and missing predictions. '
        'A neural correction improved some historical dates, but its additional benefit was small and uncertain in held-out warm seasons and in later-year heat-exposure estimates. '
        'Using future daily temperatures from five climate models, four phenology models projected increased exposure to days reaching 30 °C between a flowering proxy and the milk stage. '
        'Southern Mediterranean locations consistently had the highest future absolute exposure, although the size of the increase and the region with the largest increase depended on model choice. '
        'These results support separating robust geographic patterns from sensitive numerical projections. '
        'The exposure indicators describe air temperature during simulated development; they do not directly estimate crop injury, yield loss or the benefits of changing management.')

    sections={heading:paragraphs for heading,paragraphs in article['sections']}
    intro=[
        'Heat exposure during flowering and grain development is a central consideration in assessments of climate impacts '
        'on maize. High temperatures can disrupt reproductive processes and reduce grain production (Lizaso et al., 2018). '
        'Exposure depends on both the weather and the timing and duration of the growth stages experiencing it. '
        'Changes in crop calendars and growing periods can therefore alter projected climate impacts (Minoli et al., 2022; '
        'Kusmec and Schnable, 2024). Reliable assessment requires understanding uncertainty in the exposure windows themselves, '
        'as well as uncertainty in future temperatures.',
        'Climate-impact applications commonly obtain flowering, grain-development and maturity dates from phenology models. '
        'A shift in flowering can move a sensitive window into or out of a hot spell; a change in stage duration can add '
        'or remove days from that window. These two changes can reinforce or offset one another under the same weather. '
        'Consequently, a date error does not have a fixed exposure consequence: its effect depends on the timing of hot '
        'days relative to both stage boundaries. This makes stage timing and duration an explicit source of uncertainty '
        'in heat-exposure predictions.',
        'Current phenology approaches represent these dates in different ways (Jones et al., 2017). Thermal models accumulate development '
        'through temperature-response functions and successive stage requirements. Linear and nonlinear responses can '
        'produce different developmental rates, particularly near and above optimal temperatures (Kim et al., 2012; Kumudini et al., 2014; '
        'Wang et al., 2015; Kang et al., 2024). Machine learning provides corrections to process-model dates, while sequence '
        'networks use weather history to adjust development. Hybrid and physics-guided learning combine these approaches '
        '(Reichstein et al., 2019; Ou et al., 2025). Their greater flexibility can improve historical predictions, but '
        'calibration and independent validation remain consequential (Wallach et al., 2021).',
        'Historical timing accuracy alone does not establish how well an exposure window is positioned or how its '
        'duration responds to warming. Models that reproduce observed dates can diverge under more frequent supra-optimal '
        'temperatures (Wang et al., 2015), and temperature-response formulation affects crop projection uncertainty '
        '(Wang et al., 2017). A pooled timing score also combines observations with different stage criteria and temporal '
        'constraints. The unresolved application question is how differences in predicted flowering dates and stage '
        'duration propagate into heat-exposure estimates, and whether the resulting uncertainty changes projected '
        'magnitudes, regional patterns or both.',
        'The objectives were to (i) evaluate predictions of key-stage dates across locations, years and warm seasons '
        'using contrasting model structures; (ii) separate the contributions of flowering-date shifts and '
        'flowering-to-milk duration changes to historical heat-exposure differences under identical weather; and '
        '(iii) identify which future exposure conclusions remain consistent across stage-timing predictions and '
        'climate forcing. European observations provide complementary temporal and geographic coverage. Recorded '
        'stage windows, controlled timing perturbations and explicit endpoint availability connect prediction '
        'uncertainty to the heat-exposure quantities used in climate-impact assessment.']
    method=deepcopy(sections)
    method['2.1. Overall workflow']=[
        'The workflow evaluates uncertainty in the timing of key developmental stages and its consequences for '
        'heat-exposure assessment (Fig. 1). Five original fitted models provide alternative timing predictions. '
        'Additional experiments restrict evaluation targets, expand beta-response calibration, introduce a calendar comparator '
        'and refit models after withholding warm-weather groups. Historical exposure validation and SSP projections use '
        'the same fractional-overlap calculation, with explicit cohort definitions and unresolved endpoints.']
    method['2.2. Phenological observations and stage conversion']=[
        'DWD and C2D2 were selected for their complementary temporal and geographic coverage. The retained DWD '
        'observations provide a long German record spanning 1981–2025, whereas C2D2 observations from 2002–2021 '
        'extend coverage across European environments. Combining them expands the range of years and regions '
        'represented when evaluating stage-timing predictions (Hughes et al., 2023; Deutscher Wetterdienst, n.d.).',
        'The modelling cohort contains 220,281 observations from 22 European countries: 191,941 DWD dated events and '
        '28,340 C2D2 growth assessments (Fig. 2; Table S1). '
        'A dated event constrains its native reporting criterion; an assessment identifies occupancy on its recorded date. '
        'The original source codes, reporting statistics and conversion flags remain available for every record.',
        'Seventeen ordered outputs carry the harmonized labels VE, V1–V9, VT and R1–R6 (ARVALIS, 2014; Licht, 2026; Table S2). '
        'These labels index model outputs and do not establish identical biological events across sources. '
        'In particular, DWD BBCH 61 records male-flowering onset and does not establish female silking; BBCH 53 records '
        'tassel-tip visibility and does not establish full tassel emergence. Leaf-unfolding and stem-node criteria do not '
        'establish exact leaf-collar counts, and BBCH 85 does not establish dent formation. Native event names therefore '
        'define the interpretation of dated-event errors and exposure windows.',
        'C2D2 uses its reported maximum stage when available, followed by documented mean or major-stage fallbacks. '
        'Chronological cumulative maxima and earliest-record retention follow the archived processing (Fig. S1). '
        'No retained record was promoted above its original harmonized category; 58 records use provider-nonstandard codes. '
        'Post-fit sensitivities exclude nonstandard codes and restrict targets to documented morphology anchors, with dated '
        'DWD milk and maturity events analysed separately. These restrictions assess evaluation robustness rather than '
        'remove approximate targets from the original calibration (Section S16; Fig. S13). '
        'Coordinates, sowing dates and complete weather are required; sowing is restricted to March–July. '
        'Nine contradictory R5 assessments and five linked vegetative assessments were excluded by source-calendar audit '
        '(Sections S1–S2 and S9).']
    method['2.4. Phenological models'][0]=(
        'Five models represent alternative temperature responses, corrections to harmonized event dates and learning from '
        'weather sequences (Fig. 3). Each predicts seventeen ordered outputs, with parameters shared across calibration '
        'locations and years within a split. Thermal models cross successive thresholds; RF and MLP enforce nondecreasing '
        'corrected outputs. Equal arrival times are permitted. Prediction of an output carrying an Iowa label does not '
        'validate an exact Iowa event where the native criterion differs.')
    method['2.5. Joint calibration and model selection'].append(
        'A separate calibration sensitivity preserves the five spatial memberships and expands beta curvature to '
        '0.03125, 0.0625, 0.125, 0.25, 0.5, 1, 2 and 4, comparing common maximum budgets of 320 and 1,280 updates '
        '(Section S13; Fig. S10). Every candidate is evaluated only on the split’s internal calibration groups. '
        'Selection retains the availability-first rule followed by the weighted mixed loss. A calendar-duration comparator '
        'jointly calibrates seventeen ordered elapsed-day thresholds using the same observation operators, groups and '
        'objective, without temperature input. The original fits remain unchanged; independent comparisons use identical '
        'original spatial-test records. Expanded beta variants also undergo SSP sensitivity calculations.')
    method['2.6. Validation designs'].append(
        'An additional weather-domain holdout defines directly warm sequences by mean daily air temperature over the '
        'first 120 days after sowing ≥19 °C. Entire connected weather-cell/year/trial groups containing any such sequence '
        'are withheld before model fitting. An independently seeded 20% of the remaining cooler-source groups supplies '
        'tuning. Beta, MLP, linear thermal and calendar models are fitted using source data only; normalization and '
        'MLP cross-fitted teachers exclude all target groups. Directly warm targets are distinguished from cooler '
        'sequences included through group linkage (Section S14; Fig. S11). This hindcast tests warm-weather transfer '
        'within observed European conditions; it does not validate future counterfactual responses.')
    method['2.7. Performance indicators and analysis'].append(
        'Source-specific scores retain dated-arrival and interval-compatibility operators separately. Conservative '
        'dated-kernel analyses use native DWD BBCH 75 and 87 events. The broader morphology-anchor subset retains '
        'documented correspondences at BBCH 09, 59, 71, 73, 75 and 87, with source/operator components reported separately. '
        'These anchors do not establish equal population thresholds. Native-code and chronology checks bind each '
        'restriction to the original label identity (Section S16).')
    method['2.7. Performance indicators and analysis']=[
        text.replace(' and Fig. S9','').replace(' and Fig. 5','')
        for text in method['2.7. Performance indicators and analysis']]
    method['2.8. Weather-exposure assessment'][0]=(
        'Historical exposure uses the predicted flowering-proxy and milk outputs labelled R1 and R3, with identical '
        'weather and sowing dates for every model. Equation (3) integrates days with daily maximum air temperature '
        '≥30 °C using fractional daily overlap; thresholds of 25 and 35 °C provide sensitivities. '
        'Europe-wide model disagreement requires positive finite windows under all five original models. '
        'Location means average available sequences; European and zone summaries give locations equal weight '
        '(Section S8). Exposure validation pools DWD and C2D2 sequences with both recorded flowering (R1) and '
        'milk-stage (R3) dates in the same planting sequence. Both sources receive identical date treatment, '
        'and all locations with valid paired dates are eligible. Recorded and simulated windows use the same '
        'daily weather. MAE and bias compare simulated and recorded-window exposure on identical matched '
        'sequences, with paired whole-cell bootstrap intervals (Section S15; Fig. S12). '
        'The exposure indicators do not estimate crop injury.')
    method['2.9. SSP climate projections and model-component diagnostics']=[
        'Daily minimum and maximum temperatures from five NEX-GDDP-CMIP6 climate models drive SSP2-4.5 and SSP5-8.5 '
        'simulations for 2041–2060 relative to 1995–2014 (Thrasher et al., 2022). All 4,285 observed weather-cell '
        'locations retain their median recorded sowing day and original spatially held-out parameters. '
        'Historical reference-climate predictors remain fixed. Changes compare separate 20-year period means within '
        'each GCM, with locations and GCMs weighted equally. These are fixed-management weather responses, '
        'not projections of cultivar or sowing adaptation.',
        'Maturity-date and VT-proxy-to-maturity duration comparisons distinguish the original five-model complete '
        'cohort, the four-model cohort without linear thermal, model-specific support and pairwise matched support. '
        'The first two require finite endpoints in every GCM, year and period; pairwise sensitivities retain explicit '
        'location identities. No unresolved endpoint receives an extrapolated date or zero change. '
        'Complete-case membership is reported by location, region, model and period. A crossed sum-of-squares '
        'decomposition separates GCM, phenology model and their interaction on identical location support; '
        'leave-one-model and shared-beta-group sensitivities describe dependence on ensemble membership. '
        'The components characterize the tested finite ensemble, without probabilistic or total-uncertainty interpretation.',
        'Projected heat exposure uses each GCM’s actual daily temperatures and simulated flowering-proxy-to-milk '
        'window, independently of whether maturity is reached. Matched heat-complete cohorts, rather than the '
        'more restrictive maturity cohort, support primary exposure comparisons. Absolute future exposure, its '
        'change, regional ranks and prediction availability have separate definitions. '
        'A seasonal screen compares maturity with the earlier of 31 December and the first day on or after '
        'max(sowing date, 1 July) with Tmin ≤−2.2 °C; 0 °C supplies a sensitivity. This gridded-air screen '
        'does not observe tissue temperature, freezing duration, crop death or suitability (Carter and Hesterman, 1990). '
        'Fixed-reference and perturbed-reference temperature diagnostics, full-denominator outcomes and expanded-beta '
        'SSP sensitivities are detailed in Sections S11 and S17 and Figs. S8 and S14.']

    main=[['Key Points',article['key_points']],['Plain Language Summary',[article['plain_language_summary']]],
        ['1. Introduction',intro],['2. Materials and methods',[]]]
    for heading,_ in article['sections']:
        if re.match(r'^2\.\d+',heading):main.append([heading,method[heading]])
    main += [
        ['3. Results',[]],
        ['3.1. Historical accuracy and thermal calibration controls',[
            'Under grouped random validation, MAE was 9.48 d for linear thermal, 7.19 d for the original beta model '
            'and 6.69 d for MLP. The corresponding spatial MAEs were 9.52, 7.19 and 6.70 d (Fig. 4a–b). '
            'Random and spatial comparisons retained 218,901 and 218,728 common-finite observations, respectively. '
            'The 2011 temporal holdout retained 80,273 observations: linear thermal, beta and MLP had MAEs of '
            '9.59, 7.31 and 7.23 d, while Transformer had the lowest MAE at 7.14 d. Temporal biases remained '
            'negative, so lower MAE did not consistently imply smaller absolute bias (Fig. 4c–f; Fig. S5).',
            'Expanded calibration selected κ = 0.0625 in one spatial fold and 0.125 in the other four, interior '
            'to the expanded grid (Fig. S10a). On the identical 218,728 original spatial-test records, expanded-beta '
            'MAE was 7.421 d at the 320-update budget and 7.423 d at the 1,280-update budget, versus 7.190 d for '
            'the original beta model. The paired increase at the longer budget was 0.233 d (95% interval '
            '0.210–0.259 d). Expanded beta supplied 220,276 finite errors among all 220,281 eligible records, '
            '37 more than the original beta model. Broader source-only selection therefore increased availability '
            'slightly while worsening equal-record test MAE; additional optimization did not reverse that result.',
            'The jointly calibrated calendar comparator had MAE 8.846 d at the longer budget, lower than '
            'linear thermal but higher than beta and MLP on the same records (Fig. S10b). '
            'Output-specific errors are given in Fig. S9 and biases in Fig. S6. The largest original linear-to-beta '
            'improvements occurred at late outputs; milk, early dough and maturity contributed 73% of the pooled '
            'reduction. This contrast concerns native event and occupancy targets rather than a measured physiological response.']],
        ['3.2. Observation definitions change the interpretation of model gains',[
            'MLP-minus-original-beta MAE was −0.512 d for native dated events under spatial validation '
            '(95% interval −0.553 to −0.473 d) and −0.224 d in the temporal holdout '
            '(−0.283 to −0.170 d; Fig. 5a). Assessment compatibility improved spatially by 0.314 d, '
            'but temporal assessment MAE increased by 0.215 d (0.124–0.307 d). '
            'The two operators therefore gave different conclusions about retained gains in later years.',
            'For 26,802 nonterminal spatial assessments, MLP reduced MAE by 0.360 d. Changes in interval '
            'position contributed −0.171 d and widening contributed −0.189 d, or 52.4% of the reduction '
            '(Fig. 5b). In the temporal holdout, poorer positioning was partly offset by widening. '
            'These contributions concern occupancy compatibility and do not identify unobserved arrival-date accuracy.',
            'Restricting evaluation to 42,282 dated DWD milk and maturity events retained an MLP advantage: '
            'MAE decreased from 9.007 to 8.258 d, with a paired difference of −0.750 d '
            '(−0.847 to −0.656 d). The broader 45,087-record morphology-anchor subset, which includes both '
            'operators, gave a difference of −0.757 d spatially and −0.232 d temporally (Fig. S13). '
            'Excluding all 58 provider-nonstandard records changed the pooled spatial contrast from '
            '−0.4866 to −0.4869 d. These fixed-model restrictions establish score robustness for those '
            'targets without confirming exact biological equivalence across all seventeen outputs.']],
        ['3.3. Local benefits and warm-weather transfer differ',[
            'Spatial validation supplied matched scores at 4,530 source-specific observation locations '
            '(Fig. 6). MLP had lower MAE than beta at 64.9% of locations, rising to 72.6% when at least '
            'ten records were required. The median local difference was −0.35 d, with an interquartile range '
            'of −0.97 to +0.25 d. Zone-level MLP MAE was lower in nine of ten zones; the Nemoral zone '
            'increased by 0.43 d (Fig. S7). Median support was 64 records per DWD location and six per '
            'C2D2 location. Location scores retain different mixtures of native events, '
            'assessments, stages and years.',
            'The new warm-weather holdout retained 48,084 cooler-source sequences and withheld 4,965 '
            'connected-group sequences, including 4,670 directly warm sequences. Source mean first-120-day '
            'temperature remained below 19 °C; directly warm targets began above 19 °C. '
            'The direct test contained 16,742 observations at 1,436 weather cells and all four models '
            'had complete predictions (Fig. S11). MAE was 10.929 d for linear thermal, 11.374 d for calendar, '
            '6.727 d for beta and 6.657 d for MLP. The paired MLP-minus-beta difference was −0.070 d '
            '(95% interval −0.181 to +0.045 d); dated-event and assessment intervals also spanned zero. '
            'The additional MLP benefit was consequently not clearly established in this warm-weather domain.']],
        ['3.4. Historical heat exposure distinguishes timing skill from application skill',[
            'Across Europe, 52,669 sequences at 4,521 observation locations had positive finite flowering-proxy-to-milk '
            'windows under all five original models (99.3% of eligible sequences; Fig. 7). '
            'Equal-location mean exposure to Tmax ≥30 °C ranged from 2.22 d for linear thermal to 3.56 d '
            'for Transformer. Mean within-sequence model disagreement reached 10.98 d in Mediterranean South '
            'and 7.12 d in Mediterranean North. These geographic contrasts describe simulated exposure disagreement.',
            'Pooled DWD and C2D2 recorded flowering and milk-stage dates supported exposure validation on '
            f'{exposure_spatial["common"]:,} spatial sequences at {exposure_spatial["common_weather_cells"]:,} '
            f'weather cells across {len(exposure_spatial["common_countries"])} countries (Fig. S12). '
            f'Exposure MAE was {exposure_mae["T"]:.3f} d for linear thermal, '
            f'{exposure_mae["nonlinear_T"]:.3f} d for beta and {exposure_mae["residual_MLP"]:.3f} d for MLP. '
            f'The MLP-minus-beta difference was −{abs(exposure_gain["spatial"].value):.3f} d '
            f'(95% interval −{abs(exposure_gain["spatial"].low):.3f} to −{abs(exposure_gain["spatial"].high):.3f} d), '
            f'while signed exposure bias increased by {exposure_bias:.3f} d. '
            f'On {exposure_temporal["common"]:,} temporal-test sequences, the corresponding MAE difference '
            f'was +{exposure_gain["temporal_2011"].value:.3f} d '
            f'(−{abs(exposure_gain["temporal_2011"].low):.3f} to +{exposure_gain["temporal_2011"].high:.3f} d). '
            'The spatial exposure difference was small relative to the overall errors, and the later-year '
            'comparison showed no clear gain in the pooled recorded-window validation.']],
        ['3.5. Geographic support and ensemble composition alter projected phenology spread',[
            'The original five-model comparison retained 2,722 of 4,285 locations with complete VT and maturity '
            'outputs across every GCM, year and period (Fig. 8). Under SSP5-8.5, ensemble-mean maturity '
            'advancement ranged from 6.32 d for Transformer to 17.70 d for linear thermal. '
            'Omitting linear reduced the range across model means from 11.39 to 1.89 d on these same locations; '
            'within-model GCM ranges among the other four models were 3.77–4.20 d.',
            'All 1,563 excluded locations were incomplete under linear thermal. Beta, RF and MLP each had '
            '102 incomplete locations and Transformer had 96. The four-model common cohort recovered 4,161 '
            'locations (97.1%), including 615 of 654 Atlantic North locations and five of sixteen Nemoral '
            'locations (Fig. 9a–b). On this expanded matched support, SSP5-8.5 advancement was 9.89 d for beta, '
            '9.26 d for RF, 9.18 d for MLP and 7.16 d for Transformer. Geographic support therefore changed '
            'the numerical response even with ensemble membership held fixed. Full-denominator seasonal-screen '
            'outcomes and model-specific and pairwise supports are given in Section S11.',
            'On the identical original 2,722 locations, phenology choice accounted for 83.0% of the crossed '
            'SSP5-8.5 maturity-change sum of squares with all five models, compared with 14.3% for GCM choice '
            'and 2.7% for interaction. Without linear, these shares became 22.5%, 77.0% and 0.5%. '
            'For VT-proxy-to-maturity duration change, phenology choice still accounted for 87.9% without '
            'linear (Fig. 9c–d). Dominance was therefore endpoint- and ensemble-specific. '
            'RF and MLP retain the original beta parameters; their agreement is not independent structural evidence.',
            'Expanded-beta calibration changed responses despite its higher historical MAE. On the same 4,161 '
            'locations under SSP5-8.5, maturity advancement decreased from 9.89 d for original beta to '
            '5.62 and 5.54 d for the 320- and 1,280-budget variants; duration shortening decreased from '
            '4.63 d to 2.25 and 2.18 d (Fig. S14a–b). Additional optimization had little effect compared '
            'with expanded response selection. In the controlled input diagnostic, MLP duration response '
            'changed from −3.47 d for +2 °C daily warming with fixed reference climate to +2.00 d when '
            'reference mean annual temperature also increased by 2 °C (Fig. S8). This is sensitivity to '
            'a fitted climate association, not evidence of physiological adaptation.']],
        ['3.6. Projected heat-exposure direction and the leading hotspot are more robust than magnitude',[
            'Heat exposure required complete flowering-proxy and milk windows but not complete maturity. '
            'The four-model common heat cohort therefore retained 4,279 locations (99.9%), while the '
            'five-model cohort retained 4,030. Under SSP5-8.5, mean Tmax ≥30 °C exposure increased by '
            '3.84 d for MLP, 4.11 d for beta, 4.26 d for RF and 4.29 d for Transformer on the same '
            '4,279 locations (Fig. 10a). Every model–GCM combination gave a positive regional mean '
            'change in each represented zone under both SSPs.',
            'Mediterranean South had the highest future absolute exposure in all twenty four-model–GCM '
            'combinations under each SSP (Fig. 10b). The zone with the largest increase was less stable, '
            'varying principally among Mediterranean Mountains, Mediterranean North and Pannonian '
            'environments (Fig. 10c). One SSP2-4.5 combination instead identified the small Nemoral cohort. '
            'Thus, the leading absolute hotspot was consistent while the ranking of exposure increases depended '
            'on model and forcing. At 35 °C every regional combination also increased; at 25 °C, '
            '190 of 200 regional combinations increased under SSP2-4.5 and 189 of 200 under SSP5-8.5.',
            'Expanded beta increased SSP5-8.5 exposure by 4.50 and 4.48 d at the two optimization budgets, '
            'compared with 4.11 d for original beta on the identical 4,279 locations (Fig. S14c). '
            'Calibration sensitivity consequently changed magnitude while retaining the direction of the '
            'pooled exposure increase. These indicators remain conditional on harmonized developmental '
            'windows, fixed sowing and historical reference climate; they do not quantify injury, yield '
            'loss or adaptation benefits.']],
        ['4. Discussion',[]],
        ['4.1. Learned timing gains depend on what the observations constrain',[
            'The MLP improvement in dated native events persisted when evaluation was restricted to milk and '
            'maturity anchors, whereas later-year assessment compatibility deteriorated. Historical model gains '
            'therefore have different meanings for dated arrivals and occupancy observations.',
            'A dated event constrains its provider criterion. A stage assessment constrains membership in an '
            'interval, so widening can reduce its error without more accurate boundaries. The spatial decomposition '
            'attributes approximately half of assessment improvement to widening, while temporal widening partly '
            'offsets poorer positioning. Conservative target restriction preserves evidence for some timing gains '
            'but cannot correct uncertain targets already present during fitting. Male flowering, silking, leaf '
            'unfolding, collar counts and dent formation also remain distinct biological events; a shared output '
            'index does not make their reporting criteria interchangeable.',
            'Independent crop-model evaluations emphasize the importance of calibration and measurement precision '
            '(Wallach et al., 2021). Date-based comparisons by Tan et al. (2024) and Kang et al. (2024) constrain '
            'event timing more directly than a single occupancy assessment. The present operator-specific results '
            'explain why their error magnitudes and model rankings cannot be compared directly with mixed scores. '
            'Native event definitions, operator-specific performance and target-restriction sensitivities are '
            'therefore necessary evidence for applications requiring particular biological boundaries. '
            'Unequal source and geographic support also limits representativeness: extensive German '
            'dated-event coverage does not supply equally precise endpoint evidence across all countries.']],
        ['4.2. Nonlinear thermal weather retains predictive information beyond calendar duration',[
            'Beta and MLP outperformed the calendar comparator, while linear thermal performed worse than that '
            'simple control. The historical advantage of the nonlinear response therefore retained information '
            'beyond a globally shared elapsed-day schedule, but the magnitude of improvement depended on the comparator.',
            'The expanded source-only search selected flatter interior curves, yet these choices slightly increased '
            'availability while worsening equal-record test MAE. Hierarchical fitting weights and the availability-first '
            'criterion target different features from the record-weighted evaluation mean. More optimization did '
            'not remove that distinction. The fitted response can also absorb cultivar, management, weather and '
            'observation variation omitted from the shared parameter vector; it remains an effective pooled '
            'relationship rather than an isolated physiological response.',
            'The importance of temperature-response shape is consistent with maize comparisons by Kumudini et al. '
            '(2014) and Kang et al. (2024), and with response uncertainty in crop projections (Wang et al., 2017). '
            'Environment-dependent requirements and plastic responses can improve phenology in other settings '
            '(Wu et al., 2020; Tan et al., 2024), while Bonhomme (2000) identifies limits to interpreting thermal '
            'units. Together, these findings support reporting response shape, calibration objectives, budget '
            'sensitivity and simple controls when interpreting learned-model gains. They do not identify a '
            'universally optimal or physiological beta curve.']],
        ['4.3. The additional MLP benefit weakens in independently held-out warm seasons',[
            'MLP and beta had similar accuracy in the new warm-weather holdout, with a paired interval spanning '
            'zero despite complete predictions. Better spatial or regional means consequently supplied limited '
            'evidence of additional benefit in this observed warm domain.',
            'The holdout separates groups by a predeclared first-120-day temperature condition and excludes target '
            'records from fitting, normalization and nested teachers. It tests a weather-domain shift, while '
            'other years at some locations may still contribute cooler-source observations. Its target population '
            'also contains many more assessments than dated events. Source-specific intervals likewise span zero, '
            'but neither the absence of a clear difference nor this finite threshold establishes equal performance '
            'under every warmer climate.',
            'Hybrid models can combine process structure with flexible associations (Reichstein et al., 2019; '
            'Ou et al., 2025), while structured validation and applicability analyses distinguish interpolation '
            'from unfamiliar conditions (Roberts et al., 2017; Ploton et al., 2020; Meyer and Pebesma, 2021). '
            'The warm-holdout result complements those principles by directly testing the additional correction '
            'under a withheld weather domain. Regional deployment requires evidence for the application domain '
            'and observation operator, rather than an assumption that historical average gains will persist.']],
        ['4.4. Heat-exposure hotspots are more stable than the magnitude and ranking of increases',[
            'All four competitive models and all five GCMs retained Mediterranean South as the leading future '
            'absolute-exposure region at 30 °C, while projected magnitudes and the region with the largest '
            'increase varied. The exposure application therefore supports a robust geographic conclusion '
            'alongside sensitive numerical ones.',
            'Exposure integrates the overlap of a developmental window with individual hot days. Changes in '
            'window position and width can alter this overlap even when date MAE changes little; fewer threshold '
            'exceedances can also make different windows appear equivalent in cooler regions. Pooled DWD and C2D2 '
            'validation showed similar exposure errors for MLP and beta despite better MLP dated-event accuracy, '
            'with no consistent advantage across years. This supplies direct evidence that improvement in timing scores does '
            'not translate proportionately into exposure accuracy. The validation combines recorded dates '
            'from both sources under the same treatment, while unequal numbers of paired sequences across '
            'countries limit the precision of local comparisons.',
            'Maize experiments establish the relevance of high temperature to development and reproductive '
            'processes (Lizaso et al., 2018). Climate adaptation studies also show that calendar choices can '
            'change projected outcomes, with conclusions depending on heat-damage and management assumptions '
            '(Minoli et al., 2022; Kusmec and Schnable, 2024). The present fixed-management indicators address '
            'exposure sensitivity and do not estimate those response mechanisms or adaptation benefits. '
            'Consistent absolute hotspots support prioritizing field observation and model checking, while '
            'specific exposure increments require calibration and forcing sensitivity to remain visible.']],
        ['4.5. Missing arrivals and ensemble membership change which projected response appears dominant',[
            'Removing linear thermal restored most geographic support and changed the dominant source of '
            'maturity-response variation from phenology choice to GCM choice, while phenology choice continued '
            'to dominate duration-response variation. A single ranking of uncertainty sources does not describe '
            'both endpoints or every ensemble.',
            'Requiring complete arrivals in every year, model and GCM removes a location when any one combination '
            'fails. The original northern attrition was consequently concentrated in linear thermal rather than '
            'a universal lack of predictions. Restoring support altered pooled means, whereas same-site decomposition '
            'isolated ensemble composition. Pairwise and full-denominator outcomes retain complementary information '
            'without assigning artificial dates to unresolved stages. RF and MLP share the beta backbone, and '
            'expanded-beta variants are calibration sensitivities rather than independent structural members.',
            'Multi-model maize responses remain uncertain even with more calibration information (Bassu et al., '
            '2014), while improvements evaluated against independent experiments can constrain response uncertainty '
            '(Maiorano et al., 2017; Wang et al., 2017). Here, expanded calibration altered future responses '
            'without improving historical MAE. This reinforces the distinction between a well-scored historical '
            'mapping and a constrained climate response. Finite-ensemble decomposition, ensemble-composition '
            'sensitivity and explicit geographic support provide a more defensible assessment than a single '
            'model-range comparison.']],
        ['4.6. Reference-climate associations qualify counterfactual duration responses',[
            'The MLP duration response changed sign when reference mean annual temperature was perturbed along '
            'with daily weather. Its fitted climate association therefore materially affected the interpretation '
            'of the temperature experiment.',
            'Reference climate can encode geographic differences in cultivars, management and observation '
            'populations as well as environmental conditions. Updating that association under future warming '
            'implicitly transports a spatial relationship through time; keeping it fixed defines a different '
            'conditional scenario. Neither intervention identifies physiological adaptation. SSP projections '
            'retain the historical reference predictors and therefore characterize daily-weather changes at '
            'fixed fitted context.',
            'Observed cultivar and management shifts can offset temperature effects on maize duration '
            '(Tao et al., 2014), and flexible climate associations can help historical prediction without '
            'uniquely identifying processes (Reichstein et al., 2019). The opposite duration responses show '
            'why future predictor policies need an explicit scientific interpretation. Physiological or '
            'adaptation claims require independent cultivar, management or experimental evidence beyond '
            'these associations.']],
        ['5. Conclusions',[
            'Native observation definitions distinguish event-arrival skill from occupancy compatibility and '
            'prevent harmonized labels from implying unverified biological equivalence. MLP timing gains '
            'persisted on dated milk and maturity targets, but approximately half of its spatial assessment '
            'improvement arose from interval widening, and no clear additional gain was established in the '
            'warm-weather holdout or temporal recorded-window exposure test. Calibration controls showed useful '
            'nonlinear thermal information beyond calendar duration, with response selection remaining '
            'sensitive to the objective and parameter range.',
            'Across four models and five GCMs, projected exposure to Tmax ≥30 °C increased and Mediterranean '
            'South remained the leading absolute-exposure region. Exposure magnitudes, the ranking of '
            'increases and projected developmental responses were more sensitive. Missing arrivals, '
            'geographic support, ensemble composition and reference-climate assumptions changed their '
            'interpretation. Regional climate-exposure assessment therefore requires direct application '
            'validation, domain-specific holdouts and explicit support and calibration sensitivities '
            'alongside historical timing errors.']],
    ]
    for heading in ['CRediT authorship contribution statement','Data and code availability']:
        main.append([heading,deepcopy(sections[heading])])
    for item in main:
        if item[0]=='Data and code availability':
            item[1]=[
                'The development repository is https://github.com/SmartAG-Team/maize-phenology-transferability. '
                'The accompanying data and code packages retain original observation provenance, fitted parameters, '
                'group memberships, per-figure numerical workbooks and the additional sensitivity experiments. '
                'The local revised release is identified by earths_future_revision_20261101; it does not imply '
                'that these revisions have been deposited in the public repository.',
                'Numerical results and reconstruction commands are indexed in the release documentation. '
                'File hashes bind native observation identities, saved predictions and climate inputs to the '
                'reported estimates. The public archival identifier for the revised release remains unassigned.']
    article['sections']=main
    article['figure_stems']=[f'fig{i}' for i in range(1,11)]
    article['revision_evidence']={
        '1':['observations/summary.json','observations/native_criteria_counts.csv','observations/scores.csv'],
        '2':['climate/timing_site_support.csv','climate/timing_support_sensitivity.csv','climate/season_screen_outcomes.csv'],
        '3':['climate/timing_factorial_components.csv','climate/timing_ensemble_sensitivity.csv'],
        '4':['climate/heat_ensemble_responses.csv','climate/heat_regional_robustness.csv',
            'observations/native_exposure_scores.csv','observations/pooled_exposure_verification.json'],
        '5':['calibration/selected_candidates.csv','calibration/spatial_primary_matched_scores.csv','climate/expanded_beta/timing_responses.csv'],
        '6':['calibration/warm_weather/direct_warm/scores.csv','calibration/warm_weather/protocol_before_fit.json','calibration/summary.json'],
        '7':['observations/paired_contrasts.csv','observations/interval_decomposition_scores.csv']}
    new_references=[
        'Carter, P.R., Hesterman, O.B., 1990. Handling Corn Damaged by Autumn Frost. NCH-57. Purdue University Cooperative Extension Service. Revised July 1990. https://www.extension.purdue.edu/extmedia/nch/nch-57.html',
        'Wang, E., Martre, P., Zhao, Z., Ewert, F., et al., 2017. The uncertainty of crop yield projections is reduced by improved temperature response functions. Nature Plants 3, 17102. https://doi.org/10.1038/nplants.2017.102']
    article['references'].extend(new_references)
    article['references'].sort(key=str.casefold)
    supplement=revise_supplement(supplement, observations)
    # Formal equation definitions retain their mathematics but refer to output indices.
    def native_language(value):
        if isinstance(value,str):
            return value.replace('observed Iowa stage','recorded harmonized output').replace(
                'arrival at Iowa stage','arrival at harmonized output').replace('Iowa-stage arrival','harmonized-output arrival')
        if isinstance(value,list):return [native_language(x) for x in value]
        if isinstance(value,dict):return {k:native_language(v) for k,v in value.items()}
        return value
    article,supplement=native_language(article),native_language(supplement)
    from research.iowa_beta_qc.equation_text import prepare_equation_content
    article=prepare_equation_content(article)
    supplement=prepare_equation_content(supplement,supplementary=True)
    # The active publication is built directly from the combined two-model
    # cohort; historical provider-comparison transforms are not evaluated.
    from .two_model_statistics import prepare as prepare_two_history
    from .two_model_climate import prepare as prepare_two_climate
    prepare_two_history();prepare_two_climate()
    from .two_model_weather import prepare as prepare_weather
    prepare_weather()
    from .two_model_content import integrate as integrate_two
    article,supplement=integrate_two(article,supplement)
    from .two_model_delivery import scope_content
    article,supplement=scope_content(article,supplement)
    byline = json.loads((PAPER / 'author_affiliations.json').read_text())
    for content in (article, supplement):
        content['author_details'] = byline['authors']
        content['affiliations'] = byline['affiliations']
        content['author'] = ', '.join(
            author['name'] + ('*' if author['corresponding'] else '')
            for author in byline['authors'])
    dump(PUBLICATION/'article_content.json',article)
    dump(PUBLICATION/'supplementary_content.json',supplement)
    return article,supplement


def revise_supplement(content, observations):
    result=deepcopy(content)
    exposure_cohorts = {row['protocol']: row for row in observations['native_exposure_cohorts']}
    spatial, temporal = exposure_cohorts['spatial'], exposure_cohorts['temporal_2011']
    # Promote the operator figure to the main paper; move pooled output MAE to S9.
    for _,paragraphs in result['sections']:
        for i,text in enumerate(paragraphs):
            text=re.sub(r'Fig\. S9(?!\d)','Fig. 5',text)
            text=re.sub(r'Fig\. 5(?!\d)\b','Fig. 5',text)
            paragraphs[i]=text
    sections={heading:paragraphs for heading,paragraphs in result['sections']}
    qualification = sections['S1. Observation sources and qualification']
    for i, paragraph in enumerate(qualification):
        qualification[i] = paragraph.replace(
            ' C2D2 growth stage assessments provide no observed stage-arrival date.', '')
    sections['S1. Observation sources and qualification'].append(
        'Native source definitions remain the primary observational targets. Iowa names index harmonized '
        'model outputs and do not establish equal biological criteria, population thresholds or exact '
        'event onsets. In particular, the DWD male-flowering date is not a female-silking date. '
        'Post-fit restrictions and their original-record identities are given in Section S16.')
    sections['S2. Point-stage crosswalk and chronological processing'].append(
        'The final retained cohort contains no chronology-promoted records. Fifty-eight records use '
        'provider-nonstandard codes. The morphology-anchor sensitivity retains documented crosswalk '
        'correspondences at BBCH 09, 59, 71, 73, 75 and 87, while dated kernel anchors retain only '
        'native DWD 75 and 87 events. These are conservative evaluation subsets rather than proof of '
        'exact equivalence or a revised physiological scale.')
    sections['S6. Temporal errors, paired contrasts and regional analysis'][7]=(
        'Residual distributions (Fig. S5), stage-specific bias (Fig. S6) and environmental-zone MAE '
        'and bias (Fig. S7) describe remaining errors and support. Output-specific MAE is given in '
        'Section S12. Matched temporal-minus-random contrasts remain in the numerical archive.')
    sections['S7. Reproducibility records'].append(
        'Additional analyses are stored in data/simulation_results/earths_future_revision_20261101. '
        'The observations, calibration, climate and climate_beta modules under '
        'code/research/earths_future_revision retain runnable reconstruction commands, source hashes, '
        'group memberships and numerical outputs. Rebuilding figures or documents does not refit '
        'models or download data. Existing experimental fits can be verified and reused; new '
        'calibration requires an explicit command.')
    sections['S8. Europe-wide historical weather-exposure comparison'].append(
        'The all-European R1-labelled to R3-labelled window is a harmonized flowering-proxy-to-milk '
        'window. Exposure validation pools recorded R1 and R3 dates from DWD and C2D2 with '
        'identical date treatment and is reported in Section S15.')
    sections['S9. Excluded calendar conflicts'][1]=(
        'The original primary fits and additional calibration and warm-weather experiments use the '
        'qualified cleaned observations. Retained original sequences preserve their archived train, '
        'tuning and test assignments. Exclusion flags derive from native record and calendar '
        'contradictions rather than prediction-error thresholds. Superseded source observations '
        'and preceding fitted results remain available as provenance.')
    sections['S11. SSP projections and temperature-input sensitivity'].extend([
        'The extended support audit retains every one of the 4,285 weather cells. All 1,563 '
        'locations excluded from the original complete cohort are incomplete under linear thermal. '
        'Removing that model restores common complete support to 4,161 cells; model-specific and '
        'pairwise analyses retain explicit identities and distinguish all-period completeness '
        'from scenario-specific matched-period completeness. No missing endpoint is assigned a '
        'zero response or an extrapolated date. The five-model same-calendar-year subset remains '
        'a separate 2,432-cell sensitivity.',
        'Crossed finite-ensemble sums of squares use the location-mean response for every '
        'GCM–phenology combination. The GCM component sums squared departures of GCM means from '
        'the grand mean, multiplied by the number of phenology levels; the phenology component '
        'uses the corresponding model means and number of GCMs. Interaction is the squared '
        'remaining crossed residual, and the three components reconstruct total sums of squares '
        'exactly. Original all-five, without-linear, leave-one-out and shared-beta-group '
        'comparisons use the same 2,722 locations. Their shares characterize the finite tested '
        'ensemble and do not include parameter or internal-variability uncertainty.',
        'Full-denominator seasonal outcomes compare predicted maturity with the first daily '
        'Tmin ≤−2.2 °C on or after max(sowing date, 1 July), capped at 31 December; 0 °C supplies '
        'a parallel screen (Carter and Hesterman, 1990). Outcomes distinguish maturity before '
        'the screen, finite maturity on or after the screen, and unresolved '
        'within 367 days. The screen does not observe tissue temperature or freezing duration '
        'and does not establish crop death or suitability. At −2.2 °C, before-screen historical '
        'fractions range from 93.47% for linear to 99.54% for MLP across the full 428,500 '
        'GCM–site–year combinations per model; under SSP5-8.5 the corresponding fractions '
        'range from 99.55% to 99.92%. All denominators and individual outcomes are retained.',
        'Projected heat exposure independently integrates GCM-specific daily Tmax at 25, 30 '
        'and 35 °C over positive, finite flowering-proxy-to-milk windows. Periods first average '
        'twenty years, then matched locations and five GCMs with equal weights. Complete heat '
        'support contains 4,030 locations for all five original models and 4,279 for the four '
        'models without linear; maturity completeness is not imposed. Regional robustness '
        'counts distinguish the highest absolute future exposure from the largest increase. '
        'All source climate cells, yearly availability, fractional exposures, individual GCM '
        'results and threshold sensitivities accompany the numerical archive.'])
    # Avoid an early S9 citation before the existing reference-climate diagnostic S8.
    sections['S12. Observation-type and interval-width diagnostics'].insert(0,
        'Spatial-test MAE across the seventeen harmonized outputs is shown in Fig. S9. '
        'Native source criteria in Tables S1–S2 qualify those output labels; pooled values '
        'retain different dated-arrival and occupancy operators. Observation-specific contrasts '
        'and interval decomposition are promoted to Fig. 5 in the main article.')
    result['sections']=[[heading,sections[heading]] for heading,_ in result['sections']]
    result['sections'].extend([
        ['S13. Expanded thermal calibration and calendar-duration comparator',[
            'The five preserved spatial splits supply exactly the original training, tuning and '
            'test unit identities. The expanded beta grid is 0.03125, 0.0625, 0.125, 0.25, '
            '0.5, 1, 2 and 4. Candidate histories continue to 1,280 updates, retaining identical '
            '320-update and 1,280-update maximum-budget comparisons. Source-only selection first '
            'minimizes the unavailable tuning fraction and then the original hierarchically '
            'weighted mixed date/assessment objective. Positive ordered thresholds and the '
            'observation scale are refitted on all eligible source groups after selection '
            '(Fig. S10). Every grid point receives the same candidate budget within a comparison.',
            'The calendar comparator accumulates one unit per elapsed day, with seventeen '
            'positive ordered thresholds. It uses the same source observations, hierarchical '
            'weights, mixed loss and tuning groups, but no temperature or site predictor. '
            'Its predictions therefore remain invariant to temperature perturbations. '
            'Comparisons among expanded beta and calendar variants use their own common-finite '
            'cohort; the primary comparison to original linear, beta and MLP additionally '
            'requires exactly the original 218,728 spatial-test label identities. '
            'Whole-weather-cell bootstrap intervals use 2,000 paired resamples. '
            'Additional predictions outside that fixed cohort are reported separately.',
            'Selected κ is 0.0625 in the first spatial fold and 0.125 in the other four at '
            'both budgets. The finite expanded search resolves the original grid-boundary '
            'selection, but it does not identify a physiological optimum or global optimization '
            'solution. Calibration and evaluation weighting differ, and availability is '
            'prioritized during selection. Original fitted models and their forecast arrays '
            'remain unchanged. Readable selected parameters, complete inner histories and '
            'all new memberships accompany the numerical data.']],
        ['S14. Independent warm-weather domain holdout',[
            'The temperature criterion and group policy are recorded in protocol_before_fit.json '
            'before fitting: first-120-day mean of daily (Tmin + Tmax)/2 ≥19 °C defines a directly '
            'warm sequence. All connected weather-cell/year/trial groups containing any directly '
            'warm sequence form the target. Remaining groups are divided with seed 171101 into '
            'fitting and independent 20% tuning groups. The split has 38,441 fitting, 9,643 tuning '
            'and 4,965 target-group sequences, including 4,670 directly warm sequences '
            '(Fig. S11). Source temperatures remain below 19 °C and direct targets begin above it.',
            'Beta and MLP use the existing source-only calibration procedures, including '
            'disjoint-group beta teachers for MLP and source-only normalization. Linear and '
            'calendar comparators use the same source groups. No target observation selects '
            'curvature, optimization duration, reporting scale, normalization or teacher fit. '
            'Target-group and directly warm scores remain separate. The latter include '
            '2,597 dated events and 14,145 assessments, with common finite predictions under '
            'all four models. Weather-cell resampling supplies 2,000 paired bootstrap '
            'intervals. The criterion tests a recorded warm-weather domain; cooler years '
            'at some target locations may remain in source groups and the experiment '
            'does not demonstrate geographical exclusion across all years or future '
            'counterfactual accuracy.']],
        ['S15. Pooled recorded-date exposure validation',[
            'Eligible sequences contain both a recorded flowering date (R1) and milk-stage date '
            '(R3) in the same planting sequence. DWD and C2D2 records receive identical date '
            'treatment, with eligibility determined by paired-date availability and validity '
            'at every location. '
            'The observed window is left-closed and right-open, with positive length '
            'inside the 367-day weather horizon. Model windows use the corresponding '
            'harmonized outputs. Equation (3) integrates the same ERA5-Land daily Tmax '
            'over observed and simulated windows at 25, 30 and 35 °C, retaining '
            'fractional daily overlap (Fig. S12).',
            f'Spatial validation has {spatial["eligible"]:,} eligible sequences and '
            f'{spatial["common"]:,} sequences with positive finite windows under every original model, '
            f'at {spatial["common_weather_cells"]:,} common weather cells across '
            f'{len(spatial["common_countries"])} countries. The matched sample contains '
            f'{spatial["common_by_source"]["DWD"]:,} DWD and '
            f'{spatial["common_by_source"]["C2D2"]:,} C2D2 sequences. '
            f'Temporal validation has {temporal["eligible"]:,} eligible and common sequences at '
            f'{temporal["common_weather_cells"]:,} cells, including '
            f'{temporal["common_by_source"]["DWD"]:,} DWD and '
            f'{temporal["common_by_source"]["C2D2"]:,} C2D2 sequences. Exposure error is simulated minus '
            'recorded-window exceedance days; MAE and signed bias use equal sequence '
            'weights on identical model support. Whole-weather-cell bootstrap '
            'intervals use 2,000 replicates. Fractional-overlap integration is identical '
            'for both sources and every model. Exposure measures air-temperature '
            'threshold exceedance during the recorded or simulated developmental window '
            'and does not estimate crop injury.']],
        ['S16. Native target restrictions and observation-operator checks',[
            'Every frozen prediction is joined uniquely to its original label identity '
            'and native BBCH code. Operator-specific scores separate native DWD dated '
            'events from C2D2 interval compatibility. The standard-code sensitivity '
            'excludes provider-imputed nonstandard codes and chronology-promoted '
            'categories; no retained record has the latter flag. Documented morphology '
            'anchors are BBCH 09, 59, 71, 73, 75 and 87. Dated kernel anchors restrict '
            'this set to native DWD milk and maturity dates (Fig. S13). Source and '
            'operator components remain explicit; the broad morphology subset '
            'does not turn assessments into observed onsets.',
            'Each cohort has identical finite records under all five original models. '
            'MAE, bias, ranks and paired differences retain whole-weather-cell '
            'bootstrap uncertainty with 2,000 resamples. Native events, code '
            'qualification, promotion flags, cohort identities and record-level '
            'errors are available in the numerical archive. The restricted '
            'evaluations reuse original fitted predictions and do not remove '
            'approximate observations during calibration or identify a biological '
            'mapping error separately from model error.']],
        ['S17. SSP sensitivity to expanded beta calibration',[
            'Both expanded-beta variants use the five spatial-fold models selected '
            'at the 320- and 1,280-update budgets in Section S13. Every annual '
            'climate job replays the original beta model under exactly the same '
            'daily forcing, sowing date, reference climate and site-to-fold assignment '
            'before generating the new schedules. Original-beta replay agrees '
            'exactly across all 300 GCM–period–year seasons (Fig. S14).',
            'Maturity and duration sensitivities use the original 2,722-site '
            'five-model cohort, the 4,161-site four-model cohort and the separately '
            'identified original-beta-plus-expanded cohort. Heat comparisons use '
            'the corresponding original 4,030- and 4,279-site heat cohorts and '
            'a separate beta-variant cohort. Thus, calibration contrasts do '
            'not substitute their larger available support for the original '
            'matched locations. Changes compare equal twenty-year means with '
            'equal site and GCM weights; GCM minima and maxima are ranges, '
            'not confidence limits. The variants are additional calibration '
            'conditions, without physiological-optimum or independent-member '
            'interpretation.']]])
    result['references'].append(
        'Carter, P.R., Hesterman, O.B., 1990. Handling Corn Damaged by Autumn Frost. NCH-57. Purdue University Cooperative Extension Service. Revised July 1990. https://www.extension.purdue.edu/extmedia/nch/nch-57.html')
    result['references'].sort(key=str.casefold)
    result['figure_stems']=[f'figs{i}' for i in range(1,15)]
    result['tables'][0]['headers'][0]='Harmonized output'
    result['tables'][0]['caption']=(
        'Table S1. Native criteria for DWD dated events and corresponding harmonized output labels. '
        'The labels do not establish exact Iowa-stage equivalence. C2D2 supplies dated occupancy '
        'assessments using provider reporting statistics, rather than observed event onsets. '
        'The individual code crosswalk and biological qualifications are given in Table S2.')
    result['tables'][1]['headers'][1]='Harmonized output label'
    for row in result['tables'][1]['rows']:
        if row[0]=='59':
            row[2]='Tassel fully emerged and separated; documented VT morphology anchor; exact population threshold and onset equivalence remain unverified.'
    result['tables'][2]['rows'].extend([
        ['Expanded beta sensitivity','Eight curvature candidates: 0.03125, 0.0625, 0.125, 0.25, 0.5, 1, 2, 4; maximum budgets 320 and 1280; preserved spatial memberships'],
        ['Calendar comparator','Seventeen jointly calibrated positive ordered elapsed-day thresholds; no temperature input; same source groups, loss and selection rule'],
        ['Warm-weather holdout','First-120-day mean temperature ≥19 °C; entire connected groups withheld; source-only fitting, tuning, normalization and teachers']])
    return result


def assemble_assets():
    """Retain unchanged original displays and promote the observation-operator figure."""
    from . import figures as revised
    reorganized=(EVIDENCE/'timing_exposure/window_prediction_scores.csv').exists()
    from .result_organization import FIGURES,rewrite,label
    from .timing_exposure_publication import renumber_references
    folder=PUBLICATION/'figures';folder.mkdir(parents=True,exist_ok=True)
    original={f'fig{i}':f'fig{i}' for i in [2,3,4,6,7,8]}
    if (EVIDENCE/'timing_exposure/verification.json').exists():
        original.pop('fig8');original['fig9']='fig8'
    original.update({f'figs{i}':f'figs{i}' for i in range(1,9)})
    original.update(fig5='figs9',graphical_abstract='graphical_abstract')
    with ZipFile(ARCHIVE) as archive:
        for new,old in original.items():
            target=FIGURES.get(new,new) if reorganized else new
            for suffix in ['.png','.xlsx','_caption.txt','_verification.json']:
                payload=archive.read('paper/figures/'+old+suffix)
                if suffix=='_caption.txt':
                    text=payload.decode()
                    if reorganized:text=renumber_references(text)
                    text=re.sub(r'^Fig\.\s*S?\d+\.',f'Fig. {label(new)}.',text)
                    if reorganized:text=rewrite(text)
                    payload=text.encode()
                (folder/(target+suffix)).write_bytes(payload)
    # Update native-output wording in the underlying vector plotting scene, not by rescaling a raster.
    from plotting import common
    from research.iowa_beta_qc.data import BASE
    from research.iowa_beta_qc.coverage_figures import figure2
    from research.iowa_beta_qc.model_structure_figure import build as model_diagram
    from research.iowa_beta_qc.site_accuracy_figure import build as site_map
    from research.iowa_beta_qc.europe_exposure_figure import build as exposure_map
    from matplotlib.text import Text
    original_finish=common._finish
    def native_finish(base,stem,fig,tables,caption,*,extra=None,inputs=()):
        target={'fig2':'fig2','fig5':'fig3','fig18':'fig6','fig19':'fig7'}[stem]
        for artist in fig.findobj(Text):
            if artist.get_text():
                artist.set_text(artist.get_text().replace('Iowa stage','Harmonized output').replace(
                    'Iowa stages','Harmonized outputs'))
        if stem in ['fig18','fig19']:
            map_axes=[ax for ax in fig.axes if getattr(ax,'_publication_panel',None)=='(a)']
            ax=map_axes[0];left,right=ax.get_xlim();bottom,top=ax.get_ylim()
            xx=left+.055*(right-left);yy=bottom+.075*(top-bottom)
            ax.plot([xx,xx+500000],[yy,yy],color='#263D48',lw=1.1,zorder=6)
            ax.text(xx+250000,yy+.028*(top-bottom),'500 km',ha='center',va='bottom',fontsize=12,zorder=6)
            extra=dict(extra or {},geographic_scale_bar=True,shared_geographic_scale=stem=='fig18')
        caption=re.sub(r'^Fig\.\s*S?\d+\.',f'Fig. {target[3:]}.',caption)
        caption=caption.replace('Iowa stages','harmonized outputs').replace('Iowa stage','harmonized output')
        caption=caption.replace('flowering-to-milk','flowering-proxy-to-milk')
        caption=caption.replace('Zone codes follow Fig. 4.','Zone codes follow Fig. S2.')
        if reorganized:
            caption=rewrite(renumber_references(caption));target=FIGURES.get(target,target)
        return original_finish(PUBLICATION,target,fig,tables,caption,extra=extra,
            inputs=[*inputs,Path(__file__)])
    common._finish=native_finish
    try:
        figure2(BASE);model_diagram(BASE);site_map(BASE);exposure_map(BASE)
    finally:common._finish=original_finish
    for stem in [*original]:
        target=FIGURES.get(stem,stem) if reorganized else stem
        path=folder/(target+'_caption.txt')
        if stem=='graphical_abstract':continue
        text=path.read_text()
        number=label(target)
        text=re.sub(r'^Fig\.\s*S?\d+\.',f'Fig. {number}.',text)
        text=text.replace('Iowa stages','harmonized outputs').replace('Iowa stage','harmonized output')
        text=text.replace('flowering-to-milk','flowering-proxy-to-milk')
        if stem=='fig9':text += (
            ' VT is a harmonized tassel proxy and does not establish full tassel emergence. '
            'The original 2,722-site cohort is contrasted with expanded support and ensemble composition '
            f'in Fig. {label(FIGURES.get("fig10","fig10")) if reorganized else "10"}.\n')
        if stem=='fig3':text += (' Output labels are harmonized categories; source-native biological criteria '
            'remain distinct (Tables S1–S2).\n')
        path.write_text(text.strip()+'\n')
    return folder


if __name__=='__main__':
    main,supplement=build_content()
    print(json.dumps(dict(abstract_words=len(main['abstract'].split()),
        key_point_characters=list(map(len,main['key_points'])),
        main_sections=len(main['sections']),supplement_sections=len(supplement['sections']))))
