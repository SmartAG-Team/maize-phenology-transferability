"""Keep supplementary evidence on regional phenology and heat-exposure conclusions."""
from copy import deepcopy
from pathlib import Path
import json
import re
import shutil

import numpy as np
import pandas as pd

from publication.cross_references import REFERENCE
from .figures import EVIDENCE,PUBLICATION,ROOT
from .verification import sha

OUT=EVIDENCE/'supplement_focus'
SECTION_MAP={1:6,2:6,3:6,4:1,5:4,6:4,7:4,8:2,9:3,10:5,11:5,12:6}
FIGURE_MAP={'figs2':'figs1','figs8':'figs2','figs9':'figs3',
    'figs10':'figs4','figs6':'figs5','focus_threshold_ensemble':'figs6'}
HEADINGS={1:'S1. Robustness of regional model-choice effects',
    2:'S2. Recorded-window accuracy and heat-exposure agreement',
    3:'S3. Timing and duration explain historical exposure differences',
    4:'S4. Native targets, source composition and transfer limits',
    5:'S5. Future exposure depends on threshold and ensemble membership',
    6:'S6. Essential methods and reproducibility'}

# Mathematics and numbering are unchanged. Every definition remains immediately
# after its editable equation in both reading formats.
DEFINITIONS={
    'S1':'Here, MAT is 1981–2010 reference mean annual temperature (°C). Index a runs over 30 years, '
        'q over the Nₐ calendar days in year a, and Tmin and Tmax are daily air temperatures '
        '(°C) at the reference weather cell. Days receive equal weight within each annual mean.',
    'S2':'Here, T = (Tmin + Tmax)/2 is daily mean air temperature (°C), and r(T) is the daily '
        'thermal increment (°C d). The fixed base, optimum and maximum are 8, 30 and 44 °C; '
        'the peak increment is 22 °C d. These are model constants, not estimated physiological optima.',
    'S3':'Here, rβ(T) is the daily beta thermal increment (°C d; Yin et al., 1995), κ is '
        'dimensionless curvature selected using calibration data, and T is in °C. The cardinal '
        'temperatures are those in Eq. S2. C(d) sums increments through day d after sowing, with '
        'C(−1) = 0 and q indexing days. For output h = 1, …, 17, θₕ is its fitted ordered '
        'threshold (°C d), dₕ the first crossing, and t̂ₕ the interpolated arrival (d). H is the '
        'number of available weather days; εᵣ = 0.01 °C d floors the interpolation denominator. '
        'If no crossing occurs, evaluation arrival remains missing. The calibration-only '
        'extension t̂ₕ with superscript fit uses εtail = 0.1 equivalent °C d per day to obtain '
        'a finite fitting loss; it never supplies reported arrivals.',
    'S4':'Here, ℒ is the dimensionless calibration loss. For DWD date record i, tᵢ is the '
        'observed day, hᵢ its output and t̂ᵢ,ₕᵢ the simulated arrival. For C2D2 assessment j, '
        'dⱼ is the assessment day, cⱼ its category and p with subscript cⱼ its probability '
        '(Eq. S5). Times are days after sowing. Weights wᵢ and vⱼ are defined in Eq. S6; '
        'λ = 0.25, the date divisor is 10 d and the probability floor is 10⁻¹⁰. ℛ penalizes '
        'squared log-scale departure from log(2) and RF/MLP adjacent-arrival reversals '
        'with coefficient 0.001; neural optimizer '
        'weight decay is separate. Fitted parameters and the assessment scale vary during '
        'calibration; these penalty coefficients remain fixed.',
    'S5':'Here, t̂ₕ is arrival at output h, τₕ its cumulative maximum across g ≤ h, and d an '
        'assessment day, all in days after sowing. The logistic function is σ(z) = 1/[1 + exp(−z)]. '
        'The calibration-fitted sday is 0.5–15 d. Categories k = 0, 1–16 and 17 denote pre-VE, '
        'intermediate outputs and R6. Provisional probabilities p̃ become p after flooring '
        'at ε = 10⁻¹⁰ and normalization over b = 0–17. Nonfinite arrivals use day 10,000 '
        '(negative infinity: zero) only inside this likelihood; they remain unavailable for scoring.',
    'S6':'Here, wᵢ and vⱼ are separately normalized DWD (D) and C2D2 (V) calibration weights. '
        'K counts represented outputs; S counts supporting source-specific weather locations, '
        'Y represented planting years, and N eligible records for source Q, output k, location '
        'ℓ and year a. Indices i/j identify records and hᵢ/cⱼ their categories. Counts are '
        'recomputed within each eligible calibration subset. Evaluation instead uses equal '
        'records or equal observation locations as specified in Section S1.',
    'S7':'Here, dᵢ is assessment day and t̂ᵢ,ₕᵢ the arrival at its recorded output. Uᵢ is '
        'the next arrival; R6 has Uᵢ = +∞. A missing next arrival is right-censored only '
        'for assessments inside the archived 0–366 d horizon; a missing current arrival '
        'remains unscored. The closest point ûᵢ in the closed interval gives signed error '
        'eᵢ = ûᵢ − dᵢ (d). Positive error denotes late simulated development. Compatible '
        'assessments and boundary ties score zero without identifying an unobserved onset.',
    'S8':'Here, d is assessment day, c the simulated interval centre and h ≥ 0 its half-width '
        '(all d). f is point-to-interval distance. B and M index beta and comparison models; '
        'A with subscripts c/h are symmetric centre/half-width contributions to the absolute-error '
        'change. They sum exactly. This diagnostic uses finite nonterminal intervals, '
        'separately from right-censored primary assessment scoring.'}


def _section_refs(match):
    old=[]
    for part in re.split(r'\s*(?:,|and)\s*',match[1]):
        numbers=[int(x) for x in re.findall(r'\d+',part)]
        if numbers:old.extend(range(numbers[0],numbers[-1]+1) if len(numbers)>1 else numbers)
    new=sorted({SECTION_MAP.get(n,n) for n in old})
    return ('Section ' if len(new)==1 else 'Sections ')+' and '.join('S'+str(n) for n in new)


def remap(text):
    def item(match):
        numbers=re.findall(r'S?\d+',match['items'])
        if match['kind'].startswith('Table'):
            if 'S2' in numbers:
                return 'Table S1 and the archived full crosswalk' if 'S1' in numbers else 'the archived full crosswalk'
            return re.sub(r'S4\b','S2',match[0])
        mapped=[]
        for n in numbers:
            if not n.startswith('S'):mapped.append(n);continue
            target=FIGURE_MAP.get('figs'+n[1:])
            if not target:return 'the archived supporting results'
            mapped.append('S'+target[4:])
        out=iter(mapped)
        return re.sub(r'S?\d+',lambda m:next(out),match[0])
    text=REFERENCE.sub(item,text)
    return re.sub(r'\bSections?\s+(S\d+(?:\s*(?:[–-]|,|and)\s*S?\d+)*)',_section_refs,text)


def threshold_rows():
    source=EVIDENCE/'heat_partition/factorial_components.csv'
    all_rows=pd.read_csv(source)
    roles=['four_on_all_five_support','all_five_on_common_support']
    rows=all_rows[all_rows.en_zone.eq('all')&all_rows.role.isin(roles)].copy()
    if len(rows)!=12 or rows.duplicated(['scenario','threshold_c','role']).any():
        raise ValueError('Twelve unique matched threshold/pathway/ensemble estimates required')
    if not rows.sites.eq(4030).all():raise ValueError('Threshold comparison must retain common support')
    np.testing.assert_allclose(rows[['phenology_share','gcm_share','interaction_share']].sum(axis=1),1.,atol=1e-12)
    return rows


def integrate(article,supplement):
    previous=deepcopy(supplement);by_number={int(re.match(r'S(\d+)',h)[1]):ps
        for h,ps in previous['sections'] if re.match(r'S\d+\.',h)}
    OUT.mkdir(parents=True,exist_ok=True)
    full_crosswalk=next(t for t in previous['tables'] if t['caption'].startswith('Table S2.'))
    pd.DataFrame(full_crosswalk['rows'],columns=full_crosswalk['headers']).to_csv(OUT/'full_bbch_crosswalk.csv',index=False)
    rows=threshold_rows();rows.to_csv(OUT/'threshold_ensemble_comparison.csv',index=False)
    def part(scenario,threshold,role):
        return rows[rows.scenario.eq(scenario)&rows.threshold_c.eq(threshold)&rows.role.eq(role)].iloc[0]
    four=part('ssp585',30,'four_on_all_five_support');five=part('ssp585',30,'all_five_on_common_support')
    four25=part('ssp585',25,'four_on_all_five_support');four35=part('ssp585',35,'four_on_all_five_support')
    warm=pd.read_csv(EVIDENCE/'calibration/warm_weather/direct_warm/scores.csv')
    warm=warm[warm.source.eq('all')&warm.model.eq('residual_MLP')&warm.metric.eq('mae_minus_beta_d')].iloc[0]
    for heading,paragraphs in article['sections']:
        paragraphs[:]=[remap(p) for p in paragraphs]
        if heading.startswith('2.5.'):
            paragraphs[:]=[p.replace('Section S4;', 'Section S5;')
                if p.startswith('A separate calibration sensitivity') else p for p in paragraphs]
    for table in article.get('tables',[]):
        table['caption']=remap(table['caption'])
    overview=('Supplementary results address the regional consequences of phenology-model '
        'choice and their implications for historical and future heat exposure. The retained '
        'checks test the scope of the main conclusions. Full crosswalks, fitting traces and '
        'secondary diagnostics remain in the numerical and code packages.')
    supplement['sections']=[
        [HEADINGS[1],[overview,
            'The large regional linear–beta contrasts persist when neighboring cells are '
            'resampled together (Fig. S1). The Mediterranean South minus Atlantic Central '
            'interaction is −16.12 d for flowering and −6.94 d for flowering-to-milk duration. '
            'Both simultaneous intervals exclude zero under 50 and 100 km blocks at both '
            'grid origins. The smaller MLP duration interaction includes zero under those '
            'blocks. These comparisons describe the observed regional mixtures; they do not '
            'adjust away climate, source or stage composition.',
            'Historical regional contrasts average sequences within observation location, '
            'then weight locations equally. Shared Exp(1) weather-cell multipliers provide '
            '4,000 draws for all models and outcomes together. The 120 regional effects '
            'and 108 direct region interactions form separate simultaneous families. '
            'For each family, the 95th percentile of the maximum standardized bootstrap '
            'deviation gives q and the band is estimate ± q × bootstrap standard deviation '
            '(Romano and Wolf, 2005). Whole cells remain intact in the 50/100 km blocks. '
            'The two origins test boundary sensitivity; neither scale is an estimated '
            'independence distance. Intervals condition on the saved fitted models.']],
        [HEADINGS[2],[
            'The recorded-window cohorts contain 22,887 common spatial sequences at 1,978 '
            'observation locations and 7,593 later-year sequences at 1,193 locations. '
            'Flowering and milk boundaries are scored as recorded dates under identical '
            'treatment across sources. DWD male-flowering onset is not female silking; '
            'C2D2 assessments do not establish identical biological onsets.',
            'Fig. S2 shows the distribution of location-level flowering, milk and duration '
            'errors with the original means and intervals, contextualizing the paired-gain '
            'analysis. Spatial mean absolute discrepancies across models '
            'are 6.47–8.69 d for flowering, 8.82–13.25 d for milk and 8.30–9.89 d for '
            'duration. Later-year ranges are 7.56–10.22, 8.76–13.40 and 7.96–8.33 d. '
            'The two validation populations differ, so these ranges do not isolate a time '
            'or warming effect.',
            'Fig. S3 places exposure MAE and signed bias on a common plane. Exposure integrates fractional '
            'days above the threshold over the same recorded or simulated window and '
            'weather. Main Fig. 5 uses beta absolute error minus comparison-model absolute '
            'error: positive gains mean improvement. Sequence gains are averaged within '
            'location. Shared weather-cell resamples estimate both axes, while four strict '
            'quadrants and five exact-tie categories retain every location. Pointwise '
            'intervals are not simultaneous across all displayed comparisons. The modest '
            'mean exposure gains and sparse southern recorded support limit extrapolation '
            'from improved flowering dates to accurate southern exposure estimates.']],
        [HEADINGS[3],[
            'The historical comparison uses the same 52,669 positive finite windows at '
            '4,521 observation locations under all five models. It describes disagreement '
            'between predictions, separately from recorded-window error. Ranges are '
            'calculated within sequence before location averaging; they differ from the '
            'range of regional model means.',
            'Duration contributes more than flowering-date differences to disagreement '
            'in Mediterranean South: mean absolute contributions are 3.71 versus 1.99 d '
            '(Fig. S4). Excluding linear on identical support retains that ordering '
            '(1.48 versus 1.07 d). Across all locations, date contributions instead exceed '
            'duration contributions (0.65 versus 0.55 d). Their signed effects can oppose '
            'one another, so component magnitudes are not additive variance shares.',
            remap(by_number[9][5]),
            'All ten model pairs are evaluated under identical weather. Absolute '
            'contributions average across comparisons within sequence, across sequences '
            'within location and equally across locations. Recorded-versus-simulated '
            'window comparisons use their own common spatial or later-year populations. '
            'All counterfactual windows must have positive duration and remain inside '
            'the archived weather horizon; boundaries are never clipped or imputed. '
            'The complete pairwise and without-linear results remain in the workbook.']],
        [HEADINGS[4],[
            'Source/composition checks qualify the pooled model comparisons (Fig. S5). '
            'The common-date sensitivity scores both sources with the same arrival-minus-'
            'recorded-date rule. It compares equal records, sources, weather cells and '
            'represented zones; common-support analyses also equalize source–stage–zone '
            'strata and represented years. Shared whole-cell multipliers retain target '
            'weights. Source-balanced common support excludes Mediterranean environments '
            'and therefore cannot independently validate native southern endpoints.',
            'Native dated events and occupancy assessments retain different meanings. '
            'The original assessment score is distance to the simulated occupancy '
            'interval (Eq. S7); widening can improve compatibility without better '
            'boundaries. In the finite nonterminal diagnostic, widening accounted for '
            '52.4% of the spatial MLP improvement, and partly offset poorer later-year '
            'positioning (Eq. S8). Native-code and dated-kernel restrictions retain '
            'source identities and do not make flowering criteria biologically identical.',
            f'The independent warm-domain holdout withheld whole connected groups containing '
            f'sequences with first-120-day mean temperature ≥19 °C. Fitting, tuning, '
            f'normalization and nested beta teachers used only cooler-source groups. '
            f'On 16,742 directly warm records, MLP-minus-beta MAE was {warm.value:.2f} d '
            f'(95% interval {warm.low:.2f} to {warm.high:.2f} d). This inconclusive extra '
            'gain is an important limit of historical ranking, not future-climate validation.',
            'Genuine source-weight refits are retained in the numerical archive. They '
            'use the same recorded-date loss for both sources and source-only tuning, '
            'with source masses 25:75, 50:50 and 75:25. Weight comparisons within those '
            'refits isolate fitting emphasis; comparisons against the original mixed-loss '
            'fits change the observation operator as well as source weighting.']],
        [HEADINGS[5],[
            'Future comparisons hold sowing, fitted parameters and historical reference '
            'climate fixed. The 1995–2014 and 2041–2060 means use the same GCM/downscaling '
            'product, with years averaged independently within periods. The four-model '
            'heat cohort retains 4,279 locations; comparisons that include linear retain '
            'the same 4,030 complete locations under every year, GCM and threshold. '
            'Exposure needs resolved flowering and milk, not maturity. Missing windows '
            'stay missing and never receive zero exposure.',
            f'At ≥30 °C under SSP5-8.5, adding linear on those identical locations changes '
            f'the phenology share from {100*four.phenology_share:.1f}% to '
            f'{100*five.phenology_share:.1f}% and absolute ensemble SD from '
            f'{four.ensemble_sd_d:.2f} to {five.ensemble_sd_d:.2f} d. Fig. S6 shows why '
            'the leading component cannot be generalized across thresholds or pathways: '
            f'with four models on the same locations, the SSP5-8.5 phenology share is '
            f'{100*four25.phenology_share:.1f}% at ≥25 °C, whereas the GCM share is '
            f'{100*four35.gcm_share:.1f}% at ≥35 °C.',
            'Regional means are formed before the exact GCM × phenology decomposition. '
            'Climate, phenology and interaction sums of squares add to the total; shares '
            'divide by that total and SD is sqrt(total SS / number of combinations). '
            'Component SDs combine in squares. Constant ensembles have zero spread and '
            'undefined shares. RF/MLP share beta components; these are finite-ensemble '
            'properties, not independent-model ANOVA or probabilities of total uncertainty '
            '(Yip et al., 2011).',
            'Calibration remains consequential: expanded beta gives SSP5-8.5 exposure '
            'increments of 4.50 and 4.48 d at the two optimization budgets, versus 4.11 d '
            'for original beta on the identical 4,279 locations, despite poorer historical '
            'equal-record MAE. Calendar and curvature controls, all threshold/region '
            'matrices and fixed-support versus expanded-support comparisons remain '
            'archived. These comparisons quantify neither adaptation nor yield loss.']],
        [HEADINGS[6],[
            'DWD contributes 191,941 dated stages (1981–2025) and C2D2 28,340 '
            'assessments (2002–2021; Hughes et al., 2023; Deutscher Wetterdienst, n.d.). '
            'Native DWD criteria are summarized in Table S1. Harmonized labels index '
            'model outputs rather than identical event onsets. C2D2 reporting-statistic '
            'flags and original label identities are preserved; no retained record was '
            'chronology promoted. The complete 63-row BBCH dictionary is supplied as '
            'supplement_focus/full_bbch_crosswalk.csv (ARVALIS, 2014; Licht, 2026). '
            'Calendar exclusions and the 1 March–31 July sowing restriction remain traceable '
            'to original record identifiers.',
            'Historical forcing uses containing 0.1° ERA5-Land cells, daily Tmin/Tmax '
            'and daylength over 367 d from sowing, plus fixed 1981–2010 reference climate '
            '(Muñoz-Sabater et al., 2021). Published EnS v8 zones define regional groups '
            '(Table S2; Metzger, 2018). Spatial validation assigns 50-km blocks to five '
            'folds and excludes calibration cells within 25 km of targets plus linked '
            'trial groups. The temporal test calibrates before 2011. An independent '
            '20% of calibration groups selects settings; no target label enters tuning.',
            'Linear and beta thermal models fit seventeen positive ordered thresholds '
            'against the mixed observation loss. RF and MLP correct beta arrivals using '
            'stage/baseline dates, sowing/reference climate and weather up to baseline '
            'arrival; three-fold groupwise beta teachers prevent in-sample residual '
            'targets. The causal Transformer uses 53 weekly weather-history tokens. A positive '
            'factor held over each subsequent seven-day block multiplies the daily linear '
            'thermal rate; accumulated progress crosses seventeen learned thresholds. It '
            'omits the static sowing/reference-climate predictors used by RF and MLP. '
            'Neural normalization uses calibration '
            'groups only. Settings are summarized in Table S3; exact features, selected '
            'parameters and optimization receipts remain in the code release.',
            'Selection first minimizes unavailable tuning predictions, then the mixed '
            'loss. Evaluation never uses the calibration-only tail extension. Overall '
            'accuracy weights records equally; window comparisons average sequences '
            'within source-specific observation location and then weight locations equally. '
            'Original score intervals use 2,000 paired whole-weather-cell draws; the new '
            'joint-gain and regional analyses use 4,000. All condition on saved fits. '
            'Future daily forcing is NASA NEX-GDDP-CMIP6 from ACCESS-CM2, CNRM-CM6-1, '
            'IPSL-CM6A-LR, MIROC6 and MPI-ESM1-2-HR (Thrasher et al., 2022). '
            'Planting windows include next-year continuation.',
            'The eight equations below retain the original mathematics. Machine-readable '
            'predictions, complete crosswalk, omitted plots and all sensitivity results '
            'are retained in supplementary_data_1.zip, supplementary_data_2.zip and '
            'reproducibility_code.zip. Source/output hashes and plotting workbooks bind '
            'the retained results to those files. Rebuild with reproduce.py --paper and '
            'check with --verify from the complete repository.']]]
    supplement['publication_equation_definitions']=dict(DEFINITIONS)
    supplement['equation_definitions']=dict(DEFINITIONS)
    supplement['equation_key']=' '.join(DEFINITIONS.values())
    if 'S8' in supplement.get('diagnostic_equations',{}):
        supplement['diagnostic_equations']['S8']['definition']=DEFINITIONS['S8']
    supplement['sections'].append(['Supplementary equations',list(DEFINITIONS.values())])
    selected_tables=[]
    for table in previous['tables']:
        label=re.match(r'Table\s+(S\d+)\.',table['caption'])[1]
        if label=='S2':continue
        t=deepcopy(table);t['after_section']=HEADINGS[6]
        if label=='S4':
            t['caption']=re.sub(r'^Table S4\.','Table S2.',t['caption'])
        elif label=='S1':
            t['caption']=('Table S1. Native DWD event criteria and harmonized output labels. '
                'C2D2 assessments retain occupancy/reporting-statistic flags. Full individual '
                'BBCH assignments are in the archived crosswalk; output labels do not establish '
                'identical biological onsets.')
        elif label=='S3':
            t['rows']=[r for r in t['rows'] if r[0] not in ['Resampling','Expanded beta sensitivity',
                'Calendar comparator','Warm-weather holdout','Source-weight sensitivity']]
        selected_tables.append(t)
    supplement['tables']=sorted(selected_tables,key=lambda t:int(re.match(r'Table S(\d+)\.',t['caption'])[1]))
    supplement['figure_stems']=[f'figs{i}' for i in range(1,7)]
    supplement['title']='Supplementary results and essential methods: '+article['title']
    organization=article['figure_organization']
    organization.update(spatial_sensitivity='figs1',consolidated_stage_windows='figs2',
        absolute_exposure='figs3',accounting='figs4',composition='figs5',threshold_ensemble='figs6')
    available=set(article['references']+previous['references'])
    for c in [article,supplement]:
        text=(' '.join(p for h,ps in c['sections'] for p in ps)+' '+str(c.get('tables',[]))).casefold()
        c['references']=sorted([r for r in available if re.search(r'(?<!\w)'+
            re.escape(r.split(',',1)[0].casefold())+r'(?!\w)',text) and
            (not (year:=re.search(r'\b(?:19|20)\d{2}[a-z]?\b',r)) or 'n.d.' in r or year[0] in text)],key=str.casefold)
    manifest=dict(complete=True,main_figures=7,supplementary_figures=6,previous_supplementary_figures=10,
        selection='Regional effects → recorded windows → historical accounting → validity → future sensitivity → essential methods',
        retained_figures=FIGURE_MAP,removed_reading_figures=['Native observation/count schematic',
            'Small native-target MLP contrast plot','Routine curvature/calendar controls','Warm-domain rank plot',
            'Source-weight refit curves'],
        checks_retained_in_text=['Native-target/occupancy interpretation','Warm-domain null result',
            'Evaluation versus calibration weighting','Future calibration sensitivity'],
        full_crosswalk_rows=len(full_crosswalk['rows']),all_original_equations_preserved=True,
        full_numerical_evidence_preserved=True)
    (OUT/'selection.json').write_text(json.dumps(manifest,indent=2)+'\n')
    source_paths=[EVIDENCE/'heat_partition/factorial_components.csv',
        EVIDENCE/'calibration/warm_weather/direct_warm/scores.csv',Path(__file__),
        Path(__file__).with_name('statistical_publication.py')]
    proof=dict(complete=True,new_fitting=False,new_statistical_estimates=False,
        source_sha256={str(p):sha(p) for p in source_paths},
        output_sha256={p.name:sha(p) for p in OUT.glob('*') if p.suffix=='.csv' or p.name=='selection.json'})
    (OUT/'verification.json').write_text(json.dumps(proof,indent=2)+'\n')
    pruning=json.loads((PUBLICATION/'pruning_manifest.json').read_text())
    pruning['focused_supplement']=manifest;pruning['supplementary_figures']=6
    (PUBLICATION/'pruning_manifest.json').write_text(json.dumps(pruning,indent=2)+'\n')
    return article,supplement


def build_threshold_figure(stem='focus_threshold_ensemble'):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from plotting import common
    from .figures import canvas,axis,clean
    from .timing_exposure_figures import _check_labels
    rows=threshold_rows();height=15.8
    components=[('phenology','#E69F00','Phenology'),('gcm','#0072B2','GCM'),('interaction','#7C848B','Interaction')]
    with plt.rc_context(common.STYLE):
        fig=canvas(height)
        for i,(scenario,title,bottom) in enumerate([('ssp245','SSP2-4.5',8.6),('ssp585','SSP5-8.5',1.5)]):
            ax=axis(fig,(1.9,bottom,16.3,4.7),height,'ab'[i])
            for j,role in enumerate(['four_on_all_five_support','all_five_on_common_support']):
                q=rows[rows.scenario.eq(scenario)&rows.role.eq(role)].set_index('threshold_c').loc[[25,30,35]]
                x=np.arange(3)+(j-.5)*.36;base=np.zeros(3)
                for component,color,label in components:
                    value=q[component+'_share'].to_numpy()*100
                    ax.bar(x,value,bottom=base,width=.31,color=color,edgecolor='#536873',
                        linewidth=.5,hatch='//' if j else None);base+=value
            ax.set(xticks=range(3),xticklabels=['25','30','35'],ylim=(0,100),yticks=[0,25,50,75,100],
                xlabel='Daily Tmax threshold (°C)',ylabel='Sum of squares (%)')
            ax.set_title(title,fontsize=12,pad=10);ax.tick_params(axis='x',length=0);clean(ax)
        fig.legend(handles=[Patch(facecolor=color,label=label) for component,color,label in components],
            loc='upper center',bbox_to_anchor=(.54,1.),ncol=3,frameon=False)
        fig.legend(handles=[Patch(facecolor='white',edgecolor='#536873',label='Four models'),
            Patch(facecolor='white',edgecolor='#536873',hatch='//',label='Five models')],
            loc='upper center',bbox_to_anchor=(.54,.938),ncol=2,frameon=False)
        _check_labels(fig)
        caption=('Fig. S6. Attribution of future heat-exposure variation depends on threshold and ensemble membership. '
            '(a) SSP2-4.5 and (b) SSP5-8.5. Bars show exact crossed GCM, phenology-model and interaction sums '
            'of squares for European mean exposure changes (2041–2060 minus 1995–2014), at daily Tmax '
            'thresholds of 25, 30 and 35 °C. Four models are beta, RF, MLP and Transformer; the five-model '
            'ensemble additionally includes linear thermal (hatched). Every comparison retains the identical '
            '4,030 complete locations. Shares describe the tested finite ensembles; RF and MLP share the beta '
            'backbone. They are not probabilities of total uncertainty. The workbook retains absolute '
            'ensemble standard deviations and regional results; geographic expansion to 4,279 four-model '
            'locations is a separate comparison.')
        return common._finish(PUBLICATION,stem,fig,[('plotted_threshold_ensembles',rows),
            ('all_regional_partitions',pd.read_csv(EVIDENCE/'heat_partition/factorial_components.csv'))],caption,
            inputs=[EVIDENCE/'heat_partition/factorial_components.csv',OUT/'verification.json',Path(__file__)],
            extra=dict(complete=True,common_support=4030,new_statistics=False,all_text_collision_checked=True))


def assemble_figures():
    source=PUBLICATION/'figures';retained=PUBLICATION/'statistical_supplement_figures'
    retained.mkdir(exist_ok=True)
    for path in source.glob('figs*'):
        if path.is_file():shutil.copy2(path,retained/path.name)
    build_threshold_figure()
    for old,new in FIGURE_MAP.items():
        base=source if old.startswith('focus_') else retained
        for suffix in ['.png','.xlsx','_caption.txt','_verification.json']:
            data=(base/(old+suffix)).read_bytes()
            if suffix=='_caption.txt':
                text=re.sub(r'^Fig\.\s*S\d+\.\s*','',data.decode())
                if not old.startswith('focus_'):text=remap(text)
                data=(f'Fig. S{new[4:]}. '+text.strip()+'\n').encode()
            (source/(new+suffix)).write_bytes(data)
    # Question-specific presentation; all original estimates remain frozen.
    from .supplement_visuals import build_all as build_visual_supplement
    build_visual_supplement()
    # Main figures keep their pixels and plotting workbooks; only pointers change.
    for path in source.glob('fig[1-7]_caption.txt'):
        text=remap(path.read_text()).replace('Zone codes follow the numerical archive.',
            'Zone codes are defined in Table S2.')
        path.write_text(text)
    archive=ROOT/'outputs/supplement_focus_20261111/superseded';archive.mkdir(parents=True,exist_ok=True)
    keep=set(FIGURE_MAP.values())
    for path in list(source.iterdir()):
        match=re.match(r'^(figs\d+|focus_[a-z_]+)(?:\.|_)',path.name)
        if match and match[1] not in keep:shutil.move(str(path),str(archive/path.name))
    return keep
