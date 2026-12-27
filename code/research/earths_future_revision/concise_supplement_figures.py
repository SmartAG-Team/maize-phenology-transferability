"""Consolidated supplementary displays selected from frozen summary estimates.

Run with ``PYTHONPATH=code .venv/bin/python -m
research.earths_future_revision.concise_supplement_figures``. No fitting,
bootstrap generation, reweighting or contribution aggregation is performed.
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from plotting import common
from .timing_exposure_figures import TIMING, DURATION, _check_labels

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / 'data/simulation_results/earths_future_revision_20261101'
OUT = EVIDENCE / 'concise_supplement'
PUBLICATION = EVIDENCE / 'publication'
PROTOCOLS = ['spatial', 'temporal_2011']
METHODS = ['record', 'source', 'location', 'zone_location', 'shared', 'DWD', 'C2D2']
METHOD_LABELS = ['Record', 'Equal source', 'Equal cell', 'Equal zone',
                 'Common strata', 'DWD', 'C2D2']
ZONES = ['all', 'MDS', 'MDN', 'MDM', 'PAN', 'LUS', 'CON', 'ATC', 'ATN', 'NEM', 'ALS']
ACCOUNTING_PROTOCOLS = ['model_spread', *PROTOCOLS]
COMPONENTS = ['abs_timing', 'abs_duration']


def _require_unique_complete(table, columns, expected):
    if table.duplicated(columns).any():
        raise ValueError(f'Saved contrasts must be unique on {columns}')
    actual = set(table[columns].itertuples(index=False, name=None))
    if actual != set(expected):
        raise ValueError(f'Incomplete saved contrast selection on {columns}')
    if not np.isfinite(table[['value', 'low', 'high']].to_numpy()).all():
        raise ValueError('Saved estimates and intervals must be finite')
    if (table.low.gt(table.value) | table.high.lt(table.value)).any():
        raise ValueError('Saved intervals must contain their point estimates')


def select_composition(scores):
    """Select the original S15/S16 MLP contrasts with each native policy intact."""
    date = scores.outcome.eq('phenology') & scores.error_policy.eq('common_date')
    heat = (scores.outcome.eq('exposure') &
            scores.error_policy.eq('common_recorded_window') & scores.threshold_c.eq(30))
    selected = scores[(date | heat) & scores.family.eq('residual_MLP') &
                      scores.metric.eq('mae_minus_beta_days') &
                      scores.protocol.isin(PROTOCOLS) & scores.method.isin(METHODS)].copy()
    _require_unique_complete(selected, ['outcome', 'protocol', 'method'],
        itertools.product(['phenology', 'exposure'], PROTOCOLS, METHODS))
    return selected


def select_accounting(summary, ensemble='all_five'):
    """Select unmodified 30 °C timing/duration estimates and sparse support."""
    selected = summary[summary.protocol.isin(ACCOUNTING_PROTOCOLS) &
                       summary.threshold_c.eq(30) & summary.ensemble.eq(ensemble) &
                       summary.metric.isin(COMPONENTS)].copy()
    _require_unique_complete(selected, ['protocol', 'en_zone', 'metric'],
        itertools.product(ACCOUNTING_PROTOCOLS, ZONES, COMPONENTS))
    return selected


def prepare():
    """Write source-bound selections and a numerical proof without recomputation."""
    OUT.mkdir(parents=True, exist_ok=True)
    score_path = EVIDENCE / 'source_balance/evaluation_scores.csv'
    support_path = EVIDENCE / 'source_balance/evaluation_support.csv'
    summary_path = EVIDENCE / 'timing_exposure/contribution_summary.csv'
    eligibility_path = EVIDENCE / 'timing_exposure/recorded_window_eligibility.csv'
    source_proof_path = EVIDENCE / 'source_balance/evaluation_complete.json'
    accounting_proof_path = EVIDENCE / 'timing_exposure/verification.json'
    source_proof = json.loads(source_proof_path.read_text())
    accounting_proof = json.loads(accounting_proof_path.read_text())
    if not source_proof['complete'] or not accounting_proof['complete']:
        raise ValueError('Frozen analysis proof is incomplete')
    for path, declared in [
        (score_path, source_proof['files']['evaluation_scores.csv']),
        (support_path, source_proof['files']['evaluation_support.csv']),
        (summary_path, accounting_proof['output_sha256']['contribution_summary.csv']),
        (eligibility_path, accounting_proof['output_sha256']['recorded_window_eligibility.csv'])]:
        if common.sha(path) != declared:
            raise ValueError(f'Frozen summary no longer matches its proof: {path}')
    scores = pd.read_csv(score_path)
    summary = pd.read_csv(summary_path)
    composition = select_composition(scores)
    accounting = select_accounting(summary)
    without_linear = select_accounting(summary, 'without_linear')
    # Same-support reference scores make the support change inspectable separately
    # from the standardized common-stratum weighting, without creating a new score.
    restricted = scores[scores.protocol.isin(PROTOCOLS) &
        scores.family.eq('residual_MLP') & scores.metric.eq('mae_minus_beta_days') &
        scores.method.isin(['shared_record', 'shared_source']) &
        ((scores.outcome.eq('phenology') & scores.error_policy.eq('common_date')) |
         (scores.outcome.eq('exposure') & scores.error_policy.eq('common_recorded_window') &
          scores.threshold_c.eq(30)))].copy()
    files = {}
    for name, table in [('composition_displayed', composition),
                        ('composition_same_support', restricted),
                        ('accounting_displayed', accounting),
                        ('accounting_without_linear', without_linear)]:
        path = OUT / f'{name}.csv'
        table.to_csv(path, index=False)
        files[path.name] = common.sha(path)
    input_paths = [score_path, support_path, summary_path, eligibility_path,
                   source_proof_path, accounting_proof_path, Path(__file__),
                   Path(__file__).with_name('source_balance_figures.py'),
                   Path(__file__).with_name('timing_exposure_figures.py')]
    proof = dict(complete=True, source_estimates_selected_without_recalculation=True,
        new_fits=False, new_resampling=False, new_estimands=False,
        source_sha256={str(p.relative_to(ROOT)): common.sha(p) for p in input_paths},
        output_sha256=files,
        composition_rows=len(composition), accounting_rows=len(accounting),
        accounting_without_linear_rows=len(without_linear),
        source_resampling=source_proof['bootstrap'],
        accounting_resampling=accounting_proof['definitions']['bootstrap'],
        accounting_support=accounting[accounting.en_zone.eq('all') &
            accounting.metric.eq('abs_timing')][['protocol', 'sequences',
                'observation_locations', 'locations']].to_dict('records'),
        support_note='Model disagreement, spatial recorded windows and later-year '
            'recorded windows have distinct populations; without-linear estimates '
            'retain exactly the same sequence support within each population.')
    (OUT / 'verification.json').write_text(json.dumps(proof, indent=2) + '\n')
    return proof


def _canvas(height):
    return plt.figure(figsize=(common.WIDTH / 2.54, height / 2.54), dpi=common.DPI)


def _clean(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis='x', color='#E1E7EB', linewidth=.6)


def _finish(stem, fig, tables, caption, **extra):
    PUBLICATION.mkdir(parents=True, exist_ok=True)
    _check_labels(fig)
    return common._finish(PUBLICATION, stem, fig, tables, caption,
        inputs=[OUT / 'verification.json', Path(__file__),
                EVIDENCE / 'source_balance/evaluation_scores.csv',
                EVIDENCE / 'source_balance/evaluation_support.csv',
                EVIDENCE / 'source_balance/evaluation_complete.json',
                EVIDENCE / 'timing_exposure/contribution_summary.csv',
                EVIDENCE / 'timing_exposure/recorded_window_eligibility.csv',
                EVIDENCE / 'timing_exposure/verification.json'],
        extra=dict(revision='earths_future_revision_20261101',
            stage_labels='Harmonized outputs; source-native definitions remain distinct',
            all_text_collision_checked=True, estimates='Selected frozen summaries; no recomputation',
            **extra))


def build_composition(stem='stat_source_composition'):
    """Four panels: saved date/exposure contrasts by spatial/later-year test."""
    prepare()
    scores = pd.read_csv(EVIDENCE / 'source_balance/evaluation_scores.csv')
    selected = select_composition(scores)
    height = 15.0
    plotted = []
    with plt.rc_context(common.STYLE):
        fig = _canvas(height)
        for outcome, left, width, col in [('phenology', 3.65, 6.5, 0),
                                         ('exposure', 11.55, 6.65, 1)]:
            entire = selected[selected.outcome.eq(outcome)]
            lo, hi = float(entire.low.min()), float(entire.high.max())
            pad = (hi - lo) * .08
            for row, (protocol, bottom, title) in enumerate([
                    ('spatial', 9.5, 'Spatial validation'),
                    ('temporal_2011', 2.0, 'Later-year validation')]):
                letter = 'abcd'[row * 2 + col]
                ax = common._axis(fig, left, bottom, width, 4.6, height, letter)
                ax.texts[0].set_position((-.02, 1.09))
                table = entire[entire.protocol.eq(protocol)].set_index('method').loc[METHODS]
                y = np.arange(len(METHODS))[::-1]
                ax.errorbar(table.value, y,
                    xerr=np.vstack([table.value-table.low, table.high-table.value]),
                    fmt='o', color=common.MODEL_COLORS['residual_MLP'],
                    ms=4.5, capsize=2.5, lw=1.1)
                ax.axvline(0, color='#657F8D', lw=.9)
                ax.set(yticks=y, yticklabels=METHOD_LABELS if col == 0 else [],
                    xlim=(lo-pad, hi+pad), ylim=(-.6, 6.6),
                    xlabel='MLP − beta\n' + ('Recorded-date MAE (d)' if col == 0
                                              else 'Exposure MAE (d)'))
                ax.set_title(title, fontsize=12, pad=12)
                ax.set_xticks([v for v in ax.get_xticks() if lo-pad <= v <= hi+pad])
                ax.tick_params(axis='y', length=0, pad=7)
                _clean(ax)
                plotted.append(table.reset_index().assign(panel=letter))
        caption = (
            'Fig. S6. Source and composition sensitivity of date and heat-exposure errors. '
            '(a, b) Buffered spatial validation; (c, d) the 2011 later-year holdout. '
            '(a, c) Recorded-date MAE and (b, d) exposure MAE at daily Tmax ≥30 °C. '
            'Points show the saved paired MLP-minus-beta contrasts; negative values mean lower MLP error. '
            'Both sources use simulated arrival minus recorded date in the date panels, retaining their '
            'distinct biological criteria; original occupancy-operator scores remain archived. '
            'The exposure panels integrate the same weather by fractional overlap between recorded '
            'or simulated flowering-proxy and milk dates. Policies align across each row: Record gives '
            'each observation equal weight; Equal source gives each source half the mass; Equal cell '
            'weights weather cells equally; Equal zone weights represented zones equally after equal '
            'cells within zones. Common strata restrict shared years and stage–zone support for dates, '
            'or shared years and zones for the fixed exposure-window endpoints, then balance sources, '
            'strata, cells and years. This changes support and weighting; record and equal-source '
            'scores on that identical restricted support accompany the workbook. DWD and C2D2 are '
            'source-specific record means. Timing and exposure panels have different cohorts and '
            'must not be interpreted as the same-window accuracy–exposure comparison. Whiskers are '
            'the original pointwise 95% intervals from 2,000 shared whole-weather-cell exponential '
            'multiplier draws, conditional on saved fits. Exposure is not crop injury.')
        return _finish(stem, fig, [('displayed_contrasts', pd.concat(plotted)),
            ('same_support_reference', pd.read_csv(OUT / 'composition_same_support.csv')),
            ('all_evaluation_scores', scores),
            ('evaluation_support', pd.read_csv(EVIDENCE / 'source_balance/evaluation_support.csv'))],
            caption, panels=4, primary_threshold_c=30,
            comparison='MLP-minus-beta; seven original weighting/source policies')


def build_accounting(stem='stat_accounting'):
    """Three panels of saved all-five timing and duration contributions."""
    prepare()
    summary = pd.read_csv(EVIDENCE / 'timing_exposure/contribution_summary.csv')
    selected = select_accounting(summary)
    without_linear = select_accounting(summary, 'without_linear')
    height = 11.5
    plotted = []
    with plt.rc_context(common.STYLE):
        fig = _canvas(height)
        for letter, protocol, left, title in [
                ('a', 'model_spread', 1.45, 'Model disagreement'),
                ('b', 'spatial', 7.45, 'Spatial windows'),
                ('c', 'temporal_2011', 13.45, 'Later-year windows')]:
            ax = common._axis(fig, left, 2.4, 4.8, 6.7, height, letter)
            ax.texts[0].set_position((-.02, 1.18))
            panel = selected[selected.protocol.eq(protocol)]
            for metric, color, shift in [('abs_timing', TIMING, -.15),
                                         ('abs_duration', DURATION, .15)]:
                table = panel[panel.metric.eq(metric)].set_index('en_zone').loc[ZONES]
                ax.errorbar(table.value, np.arange(len(ZONES)) + shift,
                    xerr=np.vstack([table.value-table.low, table.high-table.value]),
                    fmt='o', color=color, ms=4.2, capsize=2, lw=1)
                plotted.append(table.reset_index().assign(panel=letter))
            upper = max(1., float(np.ceil(panel.high.max())))
            step = max(1, int(np.ceil(upper/4)))
            ax.set(yticks=np.arange(len(ZONES)),
                yticklabels=['All' if z == 'all' else z for z in ZONES],
                ylim=(len(ZONES)-.4, -.6), xlim=(0, upper),
                xticks=np.arange(0, upper+.01, step), xlabel='Contribution (d)')
            ax.tick_params(axis='y', length=0, pad=5)
            ax.set_title(title, fontsize=12, pad=16)
            _clean(ax)
        fig.legend(handles=[
            Line2D([], [], marker='o', ls='', color=TIMING, label='Flowering date'),
            Line2D([], [], marker='o', ls='', color=DURATION, label='Duration')],
            loc='lower center', bbox_to_anchor=(.52, .005), ncol=2, frameon=False)
        caption = (
            'Fig. S10. Flowering-date and duration contributions to heat-exposure differences. '
            '(a) Disagreement among all ten pairs of five original model structures on 52,669 '
            'sequences at 4,521 observation locations. (b) Spatial recorded-window exposure error '
            'on 22,887 sequences at 1,978 observation locations; (c) later-year recorded-window '
            'error on 7,593 sequences at 1,193 observation locations. These correspond to 4,276, '
            '1,955 and 1,181 weather cells, respectively. Panel (a) has no observed exposure '
            'reference; panels (b, c) use recorded flowering-proxy and milk dates with their '
            'source-native biological qualifications. Signed differences in fractional days with '
            'Tmax ≥30 °C are split symmetrically over both orders of changing flowering date and '
            'duration under identical weather. Points are the original mean absolute contributions, '
            'averaging model pairs in (a), or model-versus-recorded comparisons in (b, c), within '
            'sequence, then sequences within observation location, then locations equally. Whiskers '
            'are original pointwise 95% whole-weather-cell bootstrap intervals (2,000 resamples), '
            'conditional on saved fits. Horizontal scales differ between (a) and (b, c). The '
            'recorded-window cohorts differ from the model-disagreement cohort and from one another; '
            'Nemoral recorded-window estimates have only three spatial and two later-year locations. '
            'Without-linear estimates retain identical support within each cohort and accompany the '
            'workbook, together with all thresholds and support counts. Components can oppose in '
            'the signed total: their absolute magnitudes are not additive variance shares, and '
            'separate component intervals do not test their difference. No controlled perturbation '
            'grid or illustrative sequence is shown; exposure does not estimate crop injury.')
        return _finish(stem, fig, [('displayed_contributions', pd.concat(plotted)),
            ('without_linear', without_linear), ('all_contribution_summary', summary),
            ('recorded_window_eligibility', pd.read_csv(
                EVIDENCE / 'timing_exposure/recorded_window_eligibility.csv'))],
            caption, panels=3, primary_threshold_c=30,
            aggregation='Comparisons within sequence; sequences within observation location; equal locations',
            interpretation='Conditional accounting; absolute contributions are not variance shares')


def build_all():
    return [build_composition(), build_accounting()]


if __name__ == '__main__':
    print(json.dumps(build_all(), indent=2))
