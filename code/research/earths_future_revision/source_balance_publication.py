"""Integrate verified source-balance evidence without selecting favorable weights."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from simulation.runner import dump
from .source_balance_fit import DEST,ROOT,CASES,MASSES,sha


def select(table,**criteria):
    q=table
    for key,value in criteria.items():q=q[q[key].eq(value)]
    if len(q)!=1:raise ValueError(('Nonunique source-balance estimate',criteria,len(q)))
    return q.iloc[0]


def estimate(row):
    return f'{row.value:+.3f} d (95% interval {row.low:+.3f} to {row.high:+.3f} d)'.replace('-','−')


def integrate(article,supplement):
    summary=DEST/'summary.json'
    if not summary.exists():return article,supplement
    proof=json.loads(summary.read_text())
    if not proof['complete']:raise ValueError('Incomplete source-balance evidence')
    e=pd.read_csv(DEST/'evaluation_scores.csv');r=pd.read_csv(DEST/'refit_scores.csv')
    common=dict(outcome='phenology',error_policy='common_date',family='residual_MLP',metric='mae_minus_beta_days')
    sp=select(e,**common,protocol='spatial',method='source')
    zone=select(e,**common,protocol='spatial',method='zone_location')
    temporal=select(e,**common,protocol='temporal_2011',method='record')
    restricted=select(e,**common,protocol='temporal_2011',method='shared_record')
    standardized=select(e,**common,protocol='temporal_2011',method='shared')
    heat={protocol:select(e,outcome='exposure',error_policy='common_recorded_window',
        family='residual_MLP',metric='mae_minus_beta_days',threshold_c=30,protocol=protocol,method='source')
        for protocol in ['spatial','temporal_2011']}
    article['abstract']=article['abstract'].replace('Recorded-window exposure MAE',
        'Spatial timing gains persisted under source and geographic weighting; temporal comparisons depended on evaluation composition. Recorded-window exposure MAE')
    sections=dict(article['sections'])
    sections['2.7. Performance indicators and analysis'].append(
        'A source-balance sensitivity assigns the same recorded-date error to DWD and C2D2: simulated arrival '
        'minus recorded day after sowing. Original benchmark-operator results remain separately traceable. '
        'The same frozen predictions are evaluated with equal records, equal source masses, equal weather cells, '
        'and equal represented zones with equal cells within zones. Shared-support analyses restrict records '
        'to years represented by both sources and stage–zone combinations present in both. They compare '
        'record means on that restricted support with equal source–stratum masses and equal cells and observed '
        'years within strata. This separates changes in support from changes in weighting. All contrasts '
        'retain identical finite records across models. Pointwise 95% intervals use 2,000 shared whole-weather-cell '
        'exponential multiplier draws, renormalized within declared target strata; they condition on fixed fits '
        '(Section S18; Figs. S15–S16). The same source and geographic estimands are applied to recorded-window exposure.')
    sections['2.5. Joint calibration and model selection'].append(
        'A separate source-weight experiment refits all five families at prespecified DWD:C2D2 masses '
        'of 25:75, 50:50 and 75:25, using the same recorded-date MAE/10 loss for both sources. '
        'Stage, location, year and within-year records are balanced within each source before the source mass '
        'is applied. The five original spatial splits and 2011 temporal split retain their fitting, tuning '
        'and test memberships, temporal forcing prefixes, source-only normalization and nested beta teachers. '
        'The initial 320-update budget and existing calibration-only extension rule are retained. These '
        'sensitivity fits preserve the original benchmark parameters and are not substituted into the SSP '
        'projections (Section S19; Fig. S17).')
    sections['3.2. Observation definitions change the interpretation of model gains'].append(
        'Under the common recorded-date rule, original-fit spatial MLP gains persisted after source and '
        f'geographic reweighting: MLP-minus-beta MAE was {estimate(sp)} with equal source mass and '
        f'{estimate(zone)} with equal represented-zone mass. Temporal comparisons depended on evaluation '
        f'composition. The unrestricted record-weighted contrast was {estimate(temporal)}; restricting '
        f'the comparison to {int(restricted.records):,} records during 2011–2021 in five shared zones gave '
        f'{estimate(restricted)}. Standardizing those same records across source–stage–zone strata gave '
        f'{estimate(standardized)} (Fig. S15). These contrasts describe different supported populations '
        'and do not identify an isolated effect of observation source or warming.')
    sections['3.4. Historical heat exposure distinguishes timing skill from application skill'].append(
        'Equal-source weighting weakened the evidence for an exposure benefit. The spatial MLP-minus-beta '
        f'exposure MAE difference was {estimate(heat["spatial"])} and the temporal difference was '
        f'{estimate(heat["temporal_2011"])}. Geographic and common-support sensitivities are shown in '
        'Fig. S16. Thus, a clear spatial timing advantage did not establish a consistently improved '
        'exposure estimate across the prespecified target populations.')
    paired=r[(r.method=='source')&(r.metric=='mae_minus_beta_days')&(r.family=='residual_MLP')]
    statements=[]
    for protocol,label in [('spatial','spatial'),('temporal_2011','temporal')]:
        q=paired[paired.protocol==protocol]
        low,high=q.value.min(),q.value.max()
        status=('all three paired intervals excluded zero in favour of MLP' if q.high.lt(0).all() else
            'all three paired intervals excluded zero in favour of beta' if q.low.gt(0).all() else
            'the paired intervals did not establish the same advantage at every source weight')
        statements.append(f'{label} MLP minus beta MAE ranged from {low:+.3f} to {high:+.3f} d; {status}')
    n=int(paired[paired.protocol=='spatial'].records.iloc[0]);nt=int(paired[paired.protocol=='temporal_2011'].records.iloc[0])
    sections['3.1. Historical accuracy and thermal calibration controls'].append(
        f'The source-weight experiment produced 18 independently calibrated five-model bundles. '
        f'Equal-source evaluation retained {n:,} common spatial records and {nt:,} common temporal records '
        'across every source mass and family. With the same recorded-date loss for both datasets, '
        +'; '.join(statements).replace('-','−')+'. '
        'Availability, all model scores and paired changes relative to the 50:50 calibration are retained '
        'with Fig. S17. Calibration-weight comparisons are conditional on one fitted realization per setting.')
    discussion=sections['4.1. Learned timing gains depend on what the observations constrain']
    discussion.insert(1,
        'The spatial MLP advantage also persisted when recorded dates from both sources were scored identically '
        'and source or geographic contributions were redistributed. The temporal contrast changed when the '
        'supported years, stages and zones changed, showing that aggregate temporal performance depends on '
        'evaluation composition. Restriction and standardization define different target populations; '
        'their results do not prove that source identity causes the performance difference. Equal-source '
        'weights balance the two datasets, while equal-zone weights describe represented environmental '
        'zones. The shared-support subset excludes Mediterranean zones because DWD does not represent '
        'those environments. Neither weighting nor restriction supplies missing observations in unsampled environments or establishes a European '
        'maize-area mean. Balanced exposure results remained less supportive of an application benefit '
        'than the spatial date-error comparison.')
    article['revision_evidence']['7'].extend(['source_balance/summary.json',
        'source_balance/evaluation_independent_verification.json','source_balance/refit_independent_verification.json'])
    article['source_balance_evidence']=dict(release='source_balance_20261108',
        summary_sha256=sha(summary),original_fits_preserved=True,uniform_date_sensitivity=True,
        all_three_source_masses_reported=True)
    supplement['sections'].extend([
        ['S18. Source and composition sensitivity of evaluation',[
            'Every original schedule is joined uniquely to the original record identity. A common-date '
            'sensitivity uses simulated arrival minus recorded date for both sources; the original benchmark '
            'operators are evaluated separately. All five models share finite record identities within '
            'each protocol. The record estimand gives every record equal mass. The source estimand gives '
            'DWD and C2D2 equal mass and weights records equally within source. The cell estimand weights '
            'observations equally within weather cell and cells equally. The zone estimand averages cell '
            'means within each represented zone and then zones equally (Fig. S15).',
            'Common support retains the intersection of recorded years and the intersection of represented '
            'stage–zone combinations across sources, determined separately in each finite evaluation cohort. '
            'Within this fixed restricted cohort, record and equal-source means are retained alongside a '
            'standardized mean with equal source–stage–zone masses, equal weather cells per stratum, equal '
            'observed years per cell and equal observations per cell-year. Unsupported strata remain '
            'excluded and their support is explicitly recorded. Phenology common support contains VE, V6, '
            'VT, R1, R3, R4 and R6 in ALS, ATC, ATN, CON and PAN, covering 2002–2021 spatially and '
            '2011–2021 temporally. It excludes Mediterranean environments. Stage, year, zone and source counts are '
            'archived. These are empirical target populations, not probability samples of European cropland.',
            'Recorded-window exposure uses the existing paired DWD/C2D2 dates and fractional daily overlap '
            'at 25, 30 and 35 °C. All window scores use the same source and geographic estimands; common '
            'support retains shared years and zones because the window endpoint pair is fixed (Fig. S16). '
            'The date treatment and weather integration are identical for both sources.',
            'For each of 2,000 replicates, an independent Exp(1) multiplier is assigned to every weather cell. '
            'All observations, sources, stages, years and models in that cell share the same multiplier. '
            'Weights are renormalized within declared target strata so each stratum retains its specified '
            'mass; positive multipliers avoid dropping sparsely represented strata. The 2.5th and 97.5th '
            'percentiles give pointwise intervals conditional on fitted models and observed support. '
            'They omit between-cell dependence, target reprocessing and retraining uncertainty. Independent '
            'nested group means reproduce every point estimate without calling the weighting helper.']],
        ['S19. Source-weight calibration sensitivity',[
            'The source masses, cases, model families, optimization policy and evaluation rules are recorded '
            'in source_balance/protocol_before_fit.json before fitting. Every retained record supplies its '
            'recorded day after sowing to a common date-error loss; no occupancy likelihood enters these '
            'new fits. Within each source, loss weights balance represented stages, locations, observed '
            'years and records within years. Those normalized weights receive DWD masses of 0.25, 0.50 or '
            '0.75 and complementary C2D2 masses. The same masses apply to tuning and nested teacher fitting.',
            'All five original model families are fitted under each source mass in all five preserved '
            'spatial folds and the preserved 2011 temporal split, giving 18 bundles and 90 model fits. '
            'Test responses are excluded from curvature selection, optimization-duration selection, '
            'normalization and three-fold beta teachers. Temporal source observations and forcing end '
            'before 1 January 2011. The original beta-curvature grid, fixed cardinal temperatures and '
            'initial 320-update budget are retained; neural budgets extend only under the existing '
            'source-validation rule. Prediction availability remains the first selection criterion, followed '
            'by source-weighted date loss. Finite tuning errors are renormalized within source before '
            'the declared masses are combined; a source without any finite prediction has no finite '
            'selection loss. Full fit, tuning, teacher and test identities are archived.',
            'Primary refit comparisons give each source equal evaluation mass regardless of calibration '
            'mass. Identical record identities finite under all five families and all three masses '
            'support every comparison within a protocol (Fig. S17). Alternative evaluation weights and '
            'source-specific scores are retained. Paired weight contrasts compare each fit with the '
            '50:50 fit on those same observations. Whole-weather-cell multiplier intervals condition '
            'on the fitted realizations. Prediction availability is reported for every source, model '
            'and mass. Changes across masses isolate the calibration weighting within this common '
            'date-based experiment; comparisons with original mixed-loss fits change the target '
            'operator as well. Original observations, benchmark fits and SSP projections are preserved.']]])
    supplement['figure_stems'].extend(['figs15','figs16','figs17'])
    supplement['tables'][2]['rows'].append(['Source-weight sensitivity',
        'DWD:C2D2 masses 25:75, 50:50 and 75:25; identical recorded-date loss for both sources; '
        'all five families in the original five spatial folds and 2011 temporal split; source-only tuning and nested teachers'])
    return article,supplement


def finalize():
    required=['evaluation_complete.json','evaluation_independent_verification.json',
        'refit_complete.json','refit_independent_verification.json','preserved_calibration_verification.json']
    for n in required:
        if not json.loads((DEST/n).read_text())['complete']:raise ValueError('Incomplete '+n)
    files=[p for p in DEST.rglob('*') if p.is_file() and p.name!='summary.json' and p.suffix!='.log']
    sources=[Path(__file__),Path(__file__).with_name('source_balance.py'),
        Path(__file__).with_name('source_balance_fit.py'),Path(__file__).with_name('source_balance_verify.py'),
        Path(__file__).with_name('source_balance_figures.py'),ROOT/'simulation/common/observations.py']
    record=dict(complete=True,release='source_balance_20261108',
        original_fits_modified=False,all_prespecified_weights_retained=True,
        fitted_bundles=18,model_fits=90,
        evaluation='Paired source, geographic and common-support sensitivity; common recorded-date treatment',
        uncertainty='Pointwise conditional whole-weather-cell multiplier intervals',
        source_sha256={str(p.relative_to(ROOT)):sha(p) for p in sources},
        output_sha256={str(p.relative_to(DEST)):sha(p) for p in files})
    (DEST/'README.md').write_text(
        '# Source and geographic balance evidence\n\n'
        'The original observations, benchmark models and SSP parameters remain unchanged. '
        'New date-based sensitivities treat recorded dates identically across DWD and C2D2. '
        'All declared source masses and all five model families are retained, including inconclusive '
        'or unfavorable comparisons. Source and zone weights define explicit empirical target populations.\n\n'
        'Metric reconstruction independently checks the preserved original calibration scores against '
        'their saved prediction records; its original fitting cache remains bound to its original code. '
        'New source-weight fitting uses separately fingerprinted inputs, code and artifacts.\n\n'
        'Reproduce saved-model evaluation: `PYTHONPATH=code:. .venv/bin/python -m '
        'research.earths_future_revision.source_balance --part evaluation`.\n\n'
        'Resume genuine fitting: `PYTHONPATH=code:. JOINT_EUROPE_DEVICE=mps .venv/bin/python -m '
        'research.earths_future_revision.source_balance_fit --workers 2`. '
        'CPU is supported by replacing mps with cpu for a new run. Existing artifacts are verified and reused.\n\n'
        'Summarize fits: `PYTHONPATH=code:. .venv/bin/python -m '
        'research.earths_future_revision.source_balance --part fits`.\n\n'
        'Independent checks: `PYTHONPATH=code:. .venv/bin/python -m '
        'research.earths_future_revision.source_balance_verify --part all`.\n\n'
        'Finalize evidence: `PYTHONPATH=code:. .venv/bin/python -m '
        'research.earths_future_revision.source_balance_publication`. '
        'The standard paper rebuild then integrates Sections S18–S19 and Figs. S15–S17.\n')
    record['output_sha256']['README.md']=sha(DEST/'README.md')
    dump(DEST/'summary.json',record)
    print('Finalized verified source-balance evidence.')


if __name__=='__main__':finalize()
