"""Finite GCM × phenology-model decomposition of regional heat changes.

The input consists of frozen fitted-model windows and saved daily-weather
exposure integrals. All locations receive equal weight. The balanced sums of
squares describe only the tested ensemble; RF and MLP share the fitted beta
backbone, so no independent-model ANOVA or population-uncertainty claim follows.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .climate import factorial_components, sha, write_json

ROOT = Path(__file__).resolve().parents[3]
CLIMATE = ROOT / 'data/simulation_results/earths_future_revision_20261101/climate'
OUT = CLIMATE.parent / 'heat_partition'
PUBLICATION = OUT / 'publication'
FAMILIES = ('T', 'nonlinear_T', 'residual_RF', 'residual_MLP', 'thermal_transformer')
FOUR = FAMILIES[1:]
GCMS = ('ACCESS-CM2', 'CNRM-CM6-1', 'IPSL-CM6A-LR', 'MIROC6', 'MPI-ESM1-2-HR')
PERIODS = ('historical', 'ssp245', 'ssp585')
THRESHOLDS = (25., 30., 35.)
COMPONENTS = ('phenology', 'gcm', 'interaction')
ZONE_ORDER = ('ATN', 'NEM', 'ALS', 'CON', 'ATC', 'LUS', 'MDM', 'PAN', 'MDN', 'MDS')


def heat_factorial_components(matrix):
    """Exact crossed SS and descriptive population SD (denominator G × M).

    Component SDs are sqrt(SS_component/(G*M)); their squares, rather than
    their values, sum to the ensemble variance. A constant ensemble has zero
    spread and undefined fractions, recorded as zeros with shares_defined=False.
    """
    x = np.asarray(matrix, float)
    answer = factorial_components(x)
    answer['shares_defined'] = bool(answer['total_ss'] > 0.)
    for name in COMPONENTS:
        answer[name + '_sd_d'] = float(np.sqrt(answer[name + '_ss'] / x.size))
    answer.update(ensemble_sd_d=float(np.sqrt(answer['total_ss'] / x.size)),
                  ensemble_min_d=float(x.min()), ensemble_max_d=float(x.max()),
                  ensemble_range_d=float(np.ptp(x)), ensemble_cells=int(x.size))
    return answer


def heat_complete_support(exposure):
    """GCM × period × year × site × family × threshold → site × family."""
    x = np.asarray(exposure)
    if x.ndim != 6 or x.shape[1] != 3:
        raise ValueError('Six exposure axes with historical and two future periods required')
    return np.isfinite(x).all(axis=(0, 1, 2, 5))


def heat_period_changes(exposure):
    """Future period means minus historical mean, without pairing calendar years.

    Any missing year propagates into its period mean; there is no imputation.
    The returned axes are GCM × pathway × site × family × threshold.
    """
    x = np.asarray(exposure, float)
    if x.ndim != 6 or x.shape[1] != 3:
        raise ValueError('Six exposure axes with historical and two future periods required')
    means = x.mean(axis=2)
    return means[:, 1:] - means[:, :1]


def regional_matrix(changes, scenario_index, threshold_index, site_mask, family_indices):
    """Equal-location regional means retaining explicit GCM × family axes."""
    x = np.asarray(changes, float)
    mask = np.asarray(site_mask, bool)
    if x.ndim != 5 or mask.shape != (x.shape[2],):
        raise ValueError('Aligned GCM, pathway, site, family, threshold axes required')
    selected = np.take(np.take(x, scenario_index, axis=1), threshold_index, axis=-1)
    selected = np.take(np.compress(mask, selected, axis=1), family_indices, axis=2)
    if not selected.shape[1] or not np.isfinite(selected).all():
        raise ValueError('Nonempty common finite locations required')
    return selected.mean(axis=1)


def _zones(sites):
    yield 'all', np.ones(len(sites), bool)
    for zone in sorted(sites.en_zone.unique()):
        yield zone, sites.en_zone.eq(zone).to_numpy()


def _compare_source(computed, reference, keys, metrics):
    """Require every recomputed cell to match an independently saved CSV row."""
    merged = computed.merge(reference, on=keys, suffixes=('_new', '_source'),
                            how='left', validate='one_to_one', indicator=True)
    if not merged['_merge'].eq('both').all():
        raise AssertionError('A recomputed regional response has no source CSV match')
    max_error = 0.
    for metric in metrics:
        new = merged[metric + '_new'].to_numpy(float)
        old = merged[metric + '_source'].to_numpy(float)
        np.testing.assert_allclose(new, old, atol=1e-10, rtol=1e-12)
        max_error = max(max_error, float(np.max(np.abs(new - old), initial=0.)))
    return dict(passed=True, matched_rows=len(merged), max_absolute_difference=max_error)


def _sensitivity(partitions, left_role, right_role, prefix):
    keys = ['scenario', 'threshold_c', 'en_zone']
    left = partitions[partitions.role.eq(left_role)]
    right = partitions[partitions.role.eq(right_role)]
    joined = left.merge(right, on=keys, suffixes=('_left', '_right'), validate='one_to_one')
    result = joined[keys].copy()
    result['sites'] = joined.sites_left
    result['comparison_sites'] = joined.sites_right
    result['left_role'], result['right_role'] = left_role, right_role
    for column in ['grand_mean_d', 'ensemble_sd_d', 'ensemble_range_d',
                   *[name + '_sd_d' for name in COMPONENTS]]:
        result['left_' + column] = joined[column + '_left']
        result['right_' + column] = joined[column + '_right']
        result[prefix + column] = joined[column + '_left'] - joined[column + '_right']
    for name in COMPONENTS:
        column = name + '_share'
        result['left_' + column] = joined[column + '_left']
        result['right_' + column] = joined[column + '_right']
        result[prefix + name + '_share_pp'] = 100 * (
            joined[column + '_left'] - joined[column + '_right'])
    return result


def prepare(source=CLIMATE, out=OUT) -> dict[str, pd.DataFrame]:
    """Rebuild matched regional heat changes, exact partitions and numerical proof.

    The primary four-model ensemble uses the 4,279 complete locations. Removing
    linear thermal from the five-model ensemble is assessed separately on the
    identical 4,030 all-five-complete locations. A third comparison holds four
    models fixed and measures the effect of expanding geographic support.
    """
    source, out = Path(source), Path(out)
    files = {name: source / name for name in ['heat_exposure_arrays.npz',
        'heat_site_support.csv', 'heat_gcm_responses.csv', 'heat_ensemble_responses.csv']}
    sites = pd.read_csv(files['heat_site_support.csv'])
    with np.load(files['heat_exposure_arrays.npz'], allow_pickle=False) as archive:
        for key, expected in [('families', FAMILIES), ('gcms', GCMS),
                              ('periods', PERIODS), ('thresholds_c', THRESHOLDS)]:
            if not np.array_equal(archive[key], np.asarray(expected)):
                raise ValueError(f'Exposure {key} axis identity or ordering changed')
        if not np.array_equal(archive['weather_cell'], sites.weather_cell.to_numpy(str)):
            raise ValueError('Exposure weather_cell axis and site table ordering differ')
        x = archive['exposure_d'].astype(float)
    if x.ndim != 6 or x.shape[:2] != (5, 3) or x.shape[3:] != (len(sites), 5, 3):
        raise ValueError('Exposure axis dimensions do not match the declared identities')
    if source.resolve() == CLIMATE.resolve() and (len(sites) != 4285 or x.shape[2] != 20):
        raise ValueError('The frozen source must contain 4,285 sites and twenty years per period')
    support = heat_complete_support(x)
    common, four = support.all(axis=1), support[:, 1:].all(axis=1)
    for column, actual in [('heat_complete_all_five', common), ('heat_complete_four', four),
                          *[('heat_complete_' + f, support[:, fi]) for fi, f in enumerate(FAMILIES)]]:
        if not np.array_equal(sites[column].to_numpy(bool), actual):
            raise AssertionError(f'Recomputed heat support differs from {column}')
    if source.resolve() == CLIMATE.resolve() and (int(common.sum()), int(four.sum())) != (4030, 4279):
        raise AssertionError('Frozen all-five/four-model complete support changed')
    means = x.mean(axis=2)
    changes = heat_period_changes(x)
    # A separate scalar GCM/pathway/model/threshold traversal checks period
    # subtraction without relying on the vectorized broadcasting expression.
    period_error = 0.
    for gi in range(len(GCMS)):
        for si in range(2):
            for fi in range(len(FAMILIES)):
                for ti in range(len(THRESHOLDS)):
                    before = x[gi, 0, :, :, fi, ti].mean(axis=0)
                    after = x[gi, si + 1, :, :, fi, ti].mean(axis=0)
                    manual = after - before
                    actual = changes[gi, si, :, fi, ti]
                    np.testing.assert_allclose(actual, manual, atol=1e-12, rtol=1e-12, equal_nan=True)
                    finite = np.isfinite(manual)
                    period_error = max(period_error, float(np.max(np.abs(actual[finite] - manual[finite]), initial=0.)))
    cohorts = [
        ('primary_four_expanded', 'four_models', 'four_model_heat_complete', four, [1, 2, 3, 4]),
        ('four_on_all_five_support', 'four_models', 'all_five_heat_complete', common, [1, 2, 3, 4]),
        ('all_five_on_common_support', 'all_five', 'all_five_heat_complete', common, [0, 1, 2, 3, 4])]
    records, response_rows, support_rows = [], [], []
    matrix_error, ss_error = 0., 0.
    for role, ensemble, cohort, mask, families in cohorts:
        for zone, zone_mask in _zones(sites):
            use = mask & zone_mask
            support_rows.append(dict(role=role, ensemble=ensemble, cohort=cohort, en_zone=zone,
                sites=int(use.sum()), candidate_sites=int(zone_mask.sum()), models=len(families), gcms=len(GCMS)))
            if not use.any():
                continue
            for si, scenario in enumerate(PERIODS[1:]):
                for ti, threshold in enumerate(THRESHOLDS):
                    matrix = regional_matrix(changes, si, ti, use, families)
                    # Reconstruct every GCM × family cell directly from saved
                    # annual exposures. This catches swapped site/family axes.
                    manual = np.empty((len(GCMS), len(families)))
                    for gi, gcm in enumerate(GCMS):
                        for fj, fi in enumerate(families):
                            before = x[gi, 0, :, :, fi, ti][:, use].mean(axis=0)
                            after = x[gi, si + 1, :, :, fi, ti][:, use].mean(axis=0)
                            manual[gi, fj] = (after - before).mean()
                            response_rows.append(dict(role=role, ensemble=ensemble, cohort=cohort,
                                gcm=gcm, scenario=scenario, threshold_c=threshold, en_zone=zone,
                                family=FAMILIES[fi], sites=int(use.sum()),
                                baseline_exposure_d=float(before.mean()), future_exposure_d=float(after.mean()),
                                change_d=float(manual[gi, fj]), fraction_sites_increasing=float((after > before).mean())))
                    np.testing.assert_allclose(matrix, manual, atol=1e-10, rtol=1e-12)
                    matrix_error = max(matrix_error, float(np.max(np.abs(matrix - manual))))
                    parts = heat_factorial_components(matrix)
                    discrepancy = abs(sum(parts[name + '_ss'] for name in COMPONENTS) - parts['total_ss'])
                    ss_error = max(ss_error, discrepancy)
                    dominant = max(COMPONENTS, key=lambda name: parts[name + '_ss']) if parts['shares_defined'] else 'none'
                    records.append(dict(role=role, ensemble=ensemble, cohort=cohort, scenario=scenario,
                        threshold_c=threshold, en_zone=zone, sites=int(use.sum()), gcms=len(GCMS),
                        models=len(families), dominant_component=dominant, **parts))
    partitions, gcms = pd.DataFrame(records), pd.DataFrame(response_rows)
    group_keys = ['role', 'ensemble', 'cohort', 'scenario', 'threshold_c', 'en_zone', 'family']
    ensemble = gcms.groupby(group_keys, sort=False).agg(sites=('sites', 'first'),
        baseline_exposure_d=('baseline_exposure_d', 'mean'), future_exposure_d=('future_exposure_d', 'mean'),
        change_d=('change_d', 'mean'), change_gcm_min_d=('change_d', 'min'), change_gcm_max_d=('change_d', 'max'),
        fraction_sites_increasing=('fraction_sites_increasing', 'mean'),
        increasing_gcms=('change_d', lambda v: int((v > 0).sum())),
        decreasing_gcms=('change_d', lambda v: int((v < 0).sum()))).reset_index()
    reference_roles = ['primary_four_expanded', 'all_five_on_common_support']
    gcm_reference = pd.read_csv(files['heat_gcm_responses.csv'])
    ensemble_reference = pd.read_csv(files['heat_ensemble_responses.csv'])
    keys = ['scenario', 'family', 'cohort', 'en_zone', 'threshold_c']
    gcm_check = _compare_source(gcms[gcms.role.isin(reference_roles)], gcm_reference,
        ['gcm', *keys], ['sites', 'baseline_exposure_d', 'future_exposure_d', 'change_d', 'fraction_sites_increasing'])
    ensemble_check = _compare_source(ensemble[ensemble.role.isin(reference_roles)], ensemble_reference,
        keys, ['sites', 'baseline_exposure_d', 'future_exposure_d', 'change_d', 'change_gcm_min_d',
               'change_gcm_max_d', 'fraction_sites_increasing', 'increasing_gcms', 'decreasing_gcms'])
    composition = _sensitivity(partitions, 'all_five_on_common_support', 'four_on_all_five_support',
                               'all_five_minus_four_')
    if not composition.sites.eq(composition.comparison_sites).all():
        raise AssertionError('Ensemble composition sensitivity changed geographic support')
    expanded = _sensitivity(partitions, 'primary_four_expanded', 'four_on_all_five_support',
                            'expanded_minus_common_')
    tables = dict(factorial_components=partitions, regional_gcm_responses=gcms,
        regional_ensemble_responses=ensemble, composition_sensitivity=composition,
        support_sensitivity=expanded, regional_support=pd.DataFrame(support_rows), site_support=sites)
    out.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(out / (name + '.csv'), index=False)
    inputs = [*files.values(), Path(__file__), Path(__file__).with_name('climate.py')]
    source_hashes = {str(path.resolve()): sha(path) for path in inputs}
    outputs = {str((out / (name + '.csv')).resolve()): sha(out / (name + '.csv')) for name in tables}
    primary = partitions[partitions.role.eq('primary_four_expanded') & partitions.threshold_c.eq(30)]
    primary_summary = []
    for scenario in PERIODS[1:]:
        one = primary[primary.scenario.eq(scenario)]
        regional = one[one.en_zone.ne('all')]
        all_europe = one[one.en_zone.eq('all')].iloc[0]
        primary_summary.append(dict(scenario=scenario,
            europe={key: all_europe[key] for key in ['grand_mean_d', 'ensemble_sd_d', 'ensemble_range_d',
                'dominant_component', *[name + '_share' for name in COMPONENTS]]},
            regional_dominance=regional.groupby('dominant_component').size().to_dict(),
            regional_ranges={key: [float(regional[key].min()), float(regional[key].max())]
                for key in ['ensemble_sd_d', 'ensemble_range_d', *[name + '_share' for name in COMPONENTS]]}))
    summary = dict(complete=True, estimand='Regional mean future-minus-historical Tmax-threshold exposure change (days)',
        period_years=dict(historical='1995–2014', future='2041–2060'), years_per_period=x.shape[2],
        primary_threshold_c=30., thresholds_c=THRESHOLDS, gcms=GCMS, families=FAMILIES,
        primary_families=FOUR, total_sites=len(sites), primary_four_sites=int(four.sum()),
        fixed_composition_support_sites=int(common.sum()), primary_30c=primary_summary,
        method='Balanced GCM × phenology-model main effects and interaction; exact sums of squares on regional means',
        absolute_spread='Population ensemble SD = sqrt(total_SS/(G*M)); component SDs = sqrt(component_SS/(G*M)); full range also saved',
        fractions='Component_SS/total_SS; zero fractions and shares_defined=False if the ensemble is constant',
        interpretation='Descriptive finite tested ensemble only; no independent-model ANOVA p-values or probabilistic total uncertainty',
        limitations=['RF and MLP share the fitted beta backbone.',
            'Regional averaging precedes decomposition; these are not site-level shares averaged within a region.',
            'Complete support requires every GCM, period, year and threshold; unresolved windows remain missing.',
            'Exposure windows use harmonized flowering-proxy to milk outputs; they do not establish female silking, injury or yield loss.',
            'Fixed sowing, fitted parameters and historical reference-climate predictors remain conditional assumptions.'],
        source_sha256=source_hashes, output_sha256=outputs)
    write_json(out / 'summary.json', summary)
    outputs_with_summary = dict(outputs, **{str((out / 'summary.json').resolve()): sha(out / 'summary.json')})
    proof = dict(complete=True, source_sha256=source_hashes, output_sha256=outputs_with_summary,
        checks=dict(axis_identities=dict(passed=True, axes=['GCM', 'period', 'year', 'weather_cell', 'family', 'threshold'],
            shape=list(x.shape), metadata_and_site_order_exact=True),
            support=dict(passed=True, recomputed_from_every_annual_value=True, primary_sites=int(four.sum()), common_sites=int(common.sum())),
            period_differences=dict(passed=True, all_cells_checked=True, max_absolute_difference=period_error),
            regional_axis_order=dict(passed=True, matrices_checked=len(partitions), max_absolute_difference=matrix_error),
            source_regional_gcm_responses=gcm_check, source_regional_ensemble_responses=ensemble_check,
            factorial_identity=dict(passed=True, matrices_checked=len(partitions), max_absolute_difference=ss_error),
            fixed_support_composition=dict(passed=True, comparisons=len(composition), site_counts_identical=True)),
        numerical_tolerance=dict(atol=1e-10, rtol=1e-12))
    write_json(out / 'verification.json', proof)
    return tables


def build_figure(stem='stat_future_heat', *, tables=None, source=CLIMATE, out=OUT,
                 publication=PUBLICATION):
    """Build the native 19 cm Fig. 7 composite and its plotting-data workbook."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from plotting import common
    from .figures import NAMES, COLORS, clean

    source, out, publication = Path(source), Path(out), Path(publication)
    if tables is None:
        tables = prepare(source=source, out=out)
    selected = tables['regional_ensemble_responses']
    selected = selected[selected.role.eq('primary_four_expanded') & selected.threshold_c.eq(30)].copy()
    points = tables['regional_gcm_responses']
    points = points[points.role.eq('primary_four_expanded') & points.threshold_c.eq(30)].copy()
    european = selected[selected.en_zone.eq('all')].copy()
    european_points = points[points.en_zone.eq('all')].copy()
    zones = [zone for zone in ZONE_ORDER if zone in selected.en_zone.unique()]
    future = selected[selected.scenario.eq('ssp585') & selected.en_zone.isin(zones)].copy()
    matrix = future.pivot(index='family', columns='en_zone', values='future_exposure_d').loc[list(FOUR), zones]
    parts = tables['factorial_components']
    common_roles = ['four_on_all_five_support', 'all_five_on_common_support']
    parts = parts[parts.role.isin(common_roles) & parts.scenario.eq('ssp585')
                  & parts.threshold_c.eq(30)].copy()
    common_zones = [zone for zone in zones if zone in parts.en_zone.unique()]
    partition_order = ['all', *common_zones]
    common_sites = int(parts[parts.en_zone.eq('all')].sites.iloc[0])
    sites = int(european.sites.iloc[0])
    height = 19.8
    component_styles = [('phenology', 'Phenology', '#E69F00'),
                        ('gcm', 'GCM', '#0072B2'), ('interaction', 'Interaction', '#7E858B')]
    with plt.rc_context({**common.STYLE, 'hatch.linewidth': .4}):
        fig = plt.figure(figsize=(19 / 2.54, height / 2.54), dpi=300)
        ax = common._axis(fig, 2.35, 15.45, 15.7, 2.9, height, 'a')
        for fi, family in enumerate(FOUR):
            for scenario, offset, marker in [('ssp245', -.16, 'o'), ('ssp585', .16, 's')]:
                row = european[european.family.eq(family) & european.scenario.eq(scenario)].iloc[0]
                g = european_points[european_points.family.eq(family) & european_points.scenario.eq(scenario)]
                g = g.set_index('gcm').loc[list(GCMS)].reset_index()
                xx = fi + offset
                ax.plot([xx, xx], [row.change_gcm_min_d, row.change_gcm_max_d],
                        color=COLORS[family], lw=1)
                for value, jitter in zip(g.change_d, np.linspace(-.055, .055, len(GCMS))):
                    ax.plot(xx + jitter, value, marker=marker, ms=4, lw=0,
                        color=COLORS[family], mfc=COLORS[family] if scenario == 'ssp245' else 'white')
                ax.plot([xx - .09, xx + .09], [row.change_d, row.change_d], color='#263D48', lw=2)
        ax.axhline(0, color='#72818A', lw=.8)
        ax.set(xticks=range(4), xticklabels=[NAMES[f].replace(' thermal', '\nthermal') for f in FOUR],
               ylabel='Exposure change (d)', xlim=(-.5, 3.5))
        ax.tick_params(axis='x', length=0)
        clean(ax)
        fig.legend(handles=[Line2D([], [], marker='o', lw=0, color='#435762', label='SSP2-4.5'),
            Line2D([], [], marker='s', lw=0, mfc='white', color='#435762', label='SSP5-8.5')],
            loc='center', bbox_to_anchor=(.55, 19.3 / height), ncol=2, frameon=False)

        ax = common._axis(fig, 3.05, 10.4, 13.7, 2.9, height, 'b')
        vmax = float(max(5., np.ceil(matrix.to_numpy().max() / 5) * 5))
        image = ax.imshow(matrix.to_numpy(), aspect='auto', cmap='YlOrRd', vmin=0, vmax=vmax)
        ax.set(yticks=range(4), yticklabels=[NAMES[f].replace(' thermal', '\nthermal') for f in FOUR],
               xticks=range(len(zones)), xticklabels=zones)
        ax.tick_params(axis='both', length=0)
        for fi, row in enumerate(matrix.to_numpy()):
            for zi, value in enumerate(row):
                ax.text(zi, fi, f'{value:.1f}', ha='center', va='center',
                        color='white' if value > vmax * .58 else '#253E4B')
        bar = fig.colorbar(image, cax=fig.add_axes([17.15 / 19, 10.4 / height, .28 / 19, 2.9 / height]))
        bar.set_label('Future exposure (d)')
        bar.set_ticks(np.arange(0, vmax + 1, 5))

        ax = common._axis(fig, 2.15, 1.5, 12.1, 6.3, height, 'c')
        yy = np.arange(len(partition_order))
        paired = {}
        for role, offset, hatch in [('four_on_all_five_support', -.17, None),
                                     ('all_five_on_common_support', .17, '//')]:
            one = parts[parts.role.eq(role)].set_index('en_zone').loc[partition_order]
            paired[role] = one
            left = np.zeros(len(partition_order))
            for component, label, color in component_styles:
                values = 100 * one[component + '_share'].to_numpy()
                ax.barh(yy + offset, values, left=left, height=.29, color=color,
                        hatch=hatch, edgecolor='#536572' if hatch else color, linewidth=.2 if hatch else 0.)
                left += values
        for y, four_sd, five_sd in zip(yy, paired[common_roles[0]].ensemble_sd_d,
                                      paired[common_roles[1]].ensemble_sd_d):
            ax.text(117, y, f'{four_sd:.2f}/{five_sd:.2f}', ha='center', va='center', clip_on=False)
        ax.text(1.17, 1.035, 'SD (d), 4/5', transform=ax.transAxes, ha='center', va='bottom')
        for y in yy[:-1] + .5:
            ax.axhline(y, color='#D7E0E5', lw=.5, zorder=0)
        ax.set(yticks=yy, yticklabels=['Europe', *common_zones], xlim=(0, 100), xticks=[0, 25, 50, 75, 100],
               ylim=(len(partition_order) - .5, -.5), xlabel='Finite-ensemble sum of squares (%)')
        ax.tick_params(axis='y', length=0)
        clean(ax, 'x')
        fig.legend(handles=[Patch(facecolor='white', edgecolor='#536572', label='Four models'),
            Patch(facecolor='white', edgecolor='#536572', hatch='//', label='Five models')],
                   loc='center', bbox_to_anchor=(.5, 9.3 / height), ncol=2, frameon=False, columnspacing=1.)
        fig.legend(handles=[Patch(facecolor=color, label=label) for _, label, color in component_styles],
                   loc='center', bbox_to_anchor=(.5, 8.65 / height), ncol=3, frameon=False, columnspacing=1.)
        caption = ('Fig. 7. Projected flowering-proxy-to-milk heat exposure and finite-ensemble spread. '
            '(a) Change in days with daily Tmax ≥30 °C from 1995–2014 to 2041–2060 for four models on '
            f'the same {sites:,} complete locations. Symbols show five individual GCMs, black marks their '
            'means and vertical lines their ranges. Circles denote SSP2-4.5 and open squares SSP5-8.5; '
            'ranges are not confidence intervals. (b) Absolute exposure under SSP5-8.5 for the same four '
            'models and locations, averaged equally over locations and GCMs within each environmental zone. '
            '(c) Exact crossed sums of squares of European and regional mean exposure changes under SSP5-8.5 '
            'attributable to phenology-model choice, GCM choice and their interaction, holding the identical '
            f'{common_sites:,} all-five-complete locations fixed. Each pair shows four models above and five '
            'models including linear thermal below (hatched). The right column gives absolute ensemble SD '
            'in days for four/five models (square root of total SS divided by 20/25 GCM–model combinations). '
            'These describe the tested '
            'finite ensemble, not probabilistic total uncertainty; RF and MLP share the fitted beta '
            'backbone. The expanded four-model support used in (a–b) is assessed separately in the numerical data. '
            'Windows use harmonized flowering-proxy and milk outputs with fractional daily overlap; '
            'they do not establish female-silking exposure, crop injury or yield loss. Sowing dates, '
            'fitted parameters and historical reference-climate predictors remain fixed.')
        workbook_tables = [('plotted_europe_changes', european), ('individual_GCMs', european_points),
            ('plotted_future_exposure', future), ('plotted_regional_partition', parts),
            ('full_partition', tables['factorial_components']),
            ('all_regional_GCMs', tables['regional_gcm_responses']),
            ('all_regional_ensemble', tables['regional_ensemble_responses']),
            ('composition_sensitivity', tables['composition_sensitivity']),
            ('support_sensitivity', tables['support_sensitivity']),
            ('regional_support', tables['regional_support']), ('site_support', tables['site_support'])]
        publication.mkdir(parents=True, exist_ok=True)
        inputs = [source / name for name in ['heat_exposure_arrays.npz', 'heat_site_support.csv',
            'heat_gcm_responses.csv', 'heat_ensemble_responses.csv']]
        inputs += [out / (name + '.csv') for name in tables]
        inputs += [out / 'summary.json', Path(__file__), Path(__file__).with_name('climate.py')]
        answer = common._finish(publication, stem, fig, workbook_tables, caption, inputs=inputs,
            extra=dict(revision='earths_future_revision_20261101',
                stage_labels='Harmonized flowering-proxy to milk outputs; native source definitions remain qualified',
                primary_support_sites=sites, primary_families=list(FOUR), primary_threshold_c=30.,
                factorial_support_sites=common_sites, factorial_roles=common_roles,
                factorial_estimand='Regional mean future-minus-historical exposure change',
                spread_definition='sqrt(SS_total/(G*M)); descriptive finite-ensemble population SD',
                no_independent_model_ANOVA=True, no_probabilistic_total_uncertainty=True))
    # The figure receipt hashes its inputs and PNG/workbook. Add every produced
    # figure file to the numerical proof, without introducing a hash cycle.
    proof_path = out / 'verification.json'
    proof = json.loads(proof_path.read_text())
    for path in sorted((publication / 'figures').glob(stem + '*')):
        if path.is_file():
            proof['output_sha256'][str(path.resolve())] = sha(path)
    proof['figure'] = dict(stem=stem, complete=True, width_cm=19., height_cm=height,
                           font_pt=12, dpi=300, all_text_within_canvas=True)
    write_json(proof_path, proof)
    return answer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=CLIMATE)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--publication', type=Path, default=PUBLICATION)
    parser.add_argument('--stem', default='stat_future_heat')
    parser.add_argument('--no-figure', action='store_true')
    args = parser.parse_args()
    tables = prepare(source=args.source, out=args.out)
    if not args.no_figure:
        print(json.dumps(build_figure(args.stem, tables=tables, source=args.source,
            out=args.out, publication=args.publication), indent=2))
    else:
        print(json.dumps(dict(complete=True, output=str(args.out)), indent=2))


if __name__ == '__main__':
    main()
