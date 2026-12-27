"""Recompute climate evidence for the author-selected three-model manuscript.

Only saved annual exposure integrals are used. Both finite-ensemble comparisons
retain the same complete locations; missing windows never receive zero exposure.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .climate import sha, write_json
from .heat_partition import (COMPONENTS, GCMS, PERIODS, THRESHOLDS,
    _compare_source, _sensitivity, heat_complete_support, heat_factorial_components,
    heat_period_changes, regional_matrix)
from .three_model_config import BETA_PAIR, EVIDENCE, FAMILIES, OUT as REVISION_OUT, ZONES

SOURCE = EVIDENCE / 'climate'
OUT = REVISION_OUT / 'climate'
SOURCE_FAMILIES = ('T', 'nonlinear_T', 'residual_RF', 'residual_MLP', 'thermal_transformer')
ROLES = {'three_models': FAMILIES, 'beta_pair': BETA_PAIR}
COHORT = 'three_model_heat_complete'
TABLE_NAMES = ('regional_gcm_responses', 'regional_ensemble_responses',
    'factorial_components', 'composition_sensitivity', 'regional_support',
    'site_support', 'hotspot_leaders', 'hotspot_counts')


def _zone_masks(sites):
    yield 'all', np.ones(len(sites), bool)
    for zone in [*ZONES, *sorted(set(sites.en_zone) - set(ZONES))]:
        mask = sites.en_zone.eq(zone).to_numpy()
        if mask.any():
            yield zone, mask


def _ensemble_means(gcms):
    return gcms.groupby(['role','ensemble','cohort','scenario','threshold_c','en_zone','family'],
        sort=False).agg(sites=('sites','first'),
            baseline_exposure_d=('baseline_exposure_d','mean'),
            future_exposure_d=('future_exposure_d','mean'), change_d=('change_d','mean'),
            change_gcm_min_d=('change_d','min'), change_gcm_max_d=('change_d','max'),
            fraction_sites_increasing=('fraction_sites_increasing','mean'),
            increasing_gcms=('change_d',lambda v: int((v>0).sum())),
            decreasing_gcms=('change_d',lambda v: int((v<0).sum()))).reset_index()


def _hotspots(gcms):
    """Leading absolute future-exposure zone for every saved GCM × model cell."""
    regional = gcms[gcms.en_zone.ne('all')].copy()
    keys = ['role','scenario','threshold_c','gcm','family']
    rows = []
    for values, q in regional.groupby(keys, sort=False):
        highest = q.future_exposure_d.max()
        tied = q[q.future_exposure_d.eq(highest)]
        # Zone order is fixed above; a true tie remains explicit in the data.
        row = tied.iloc[0]
        rows.append(dict(zip(keys, values), en_zone=row.en_zone, sites=int(row.sites),
            future_exposure_d=float(highest), baseline_exposure_d=float(row.baseline_exposure_d),
            change_d=float(row.change_d), tied_leading_zones='|'.join(tied.en_zone),
            tied_zone_count=len(tied)))
    leaders = pd.DataFrame(rows)
    counts = []
    for (role, scenario, threshold), q in leaders.groupby(['role','scenario','threshold_c'], sort=False):
        for zone in regional.en_zone.unique():
            count = int(q.en_zone.eq(zone).sum())
            counts.append(dict(role=role, scenario=scenario, threshold_c=threshold,
                en_zone=zone, leading_combinations=count, total_combinations=len(q),
                leading_fraction=count/len(q), tie_combinations=int(q.tied_zone_count.gt(1).sum())))
    return leaders, pd.DataFrame(counts)


def prepare(source=SOURCE, out=OUT) -> dict[str, pd.DataFrame]:
    """Rebuild selected-family exposures and exact regional crossed sums of squares."""
    source, out = Path(source), Path(out)
    files = {name: source/name for name in ('heat_exposure_arrays.npz',
        'heat_site_support.csv','heat_gcm_responses.csv','heat_ensemble_responses.csv')}
    source_sites = pd.read_csv(files['heat_site_support.csv'])
    with np.load(files['heat_exposure_arrays.npz'], allow_pickle=False) as archive:
        for key, expected in [('families',SOURCE_FAMILIES),('gcms',GCMS),
                ('periods',PERIODS),('thresholds_c',THRESHOLDS)]:
            if not np.array_equal(archive[key], np.asarray(expected)):
                raise ValueError(f'Frozen exposure {key} identity or ordering changed')
        cells = archive['weather_cell'].copy()
        if not np.array_equal(cells, source_sites.weather_cell.to_numpy(str)):
            raise ValueError('Exposure site axis and source site table ordering differ')
        raw = np.take(archive['exposure_d'], [SOURCE_FAMILIES.index(f) for f in FAMILIES], axis=4)
    if raw.ndim != 6 or raw.shape[:2] != (len(GCMS),3) or raw.shape[3:] != (len(source_sites),3,3):
        raise ValueError('Exposure axes do not match GCM, period, year, site, family, threshold')
    frozen = source.resolve() == SOURCE.resolve()
    if frozen and (len(source_sites) != 4285 or raw.shape[2] != 20):
        raise AssertionError('Frozen source must retain 4,285 sites and twenty years per period')
    x = raw.astype(float)
    support = heat_complete_support(x)
    common = support.all(axis=1)
    pair_complete = support[:, [FAMILIES.index(f) for f in BETA_PAIR]].all(axis=1)
    if frozen and int(common.sum()) != 4030:
        raise AssertionError('Selected three-model complete support must be exactly 4,030 sites')
    # The independently saved reference CSV has this identical location cohort.
    if not np.array_equal(common, source_sites.heat_complete_all_five.to_numpy(bool)):
        raise AssertionError('Selected support differs from the independently saved reference cohort')
    for fi, family in enumerate(FAMILIES):
        if not np.array_equal(support[:,fi], source_sites['heat_complete_'+family].to_numpy(bool)):
            raise AssertionError(f'Recomputed support differs for {family}')
    sites = source_sites[[c for c in source_sites if not c.startswith('heat_complete_')]].copy()
    sites['heat_complete_three_models'] = common
    sites['heat_complete_beta_pair'] = pair_complete
    sites['used_three_models'] = common
    sites['used_beta_pair'] = common
    for fi, family in enumerate(FAMILIES):
        sites['heat_complete_'+family] = support[:,fi]
    changes = heat_period_changes(x)
    period_error = 0.
    for gi in range(len(GCMS)):
        for si in range(2):
            for fi in range(3):
                for ti in range(3):
                    manual = x[gi,si+1,:,:,fi,ti].mean(axis=0)-x[gi,0,:,:,fi,ti].mean(axis=0)
                    actual = changes[gi,si,:,fi,ti]
                    np.testing.assert_allclose(actual,manual,atol=1e-12,rtol=1e-12,equal_nan=True)
                    finite = np.isfinite(manual)
                    period_error = max(period_error,float(np.max(np.abs(actual[finite]-manual[finite]),initial=0.)))
    responses, partitions, coverage = [], [], []
    matrix_error = ss_error = sd_error = 0.
    for role, families in ROLES.items():
        indices = [FAMILIES.index(f) for f in families]
        for zone, zone_mask in _zone_masks(sites):
            use = common & zone_mask
            coverage.append(dict(role=role,ensemble=role,cohort=COHORT,en_zone=zone,
                sites=int(use.sum()),candidate_sites=int(zone_mask.sum()),models=len(families),gcms=len(GCMS)))
            if not use.any():
                continue
            for si, scenario in enumerate(PERIODS[1:]):
                for ti, threshold in enumerate(THRESHOLDS):
                    matrix = regional_matrix(changes,si,ti,use,indices)
                    manual = np.empty((len(GCMS),len(families)))
                    for gi, gcm in enumerate(GCMS):
                        for fj, fi in enumerate(indices):
                            before = x[gi,0,:,:,fi,ti][:,use].mean(axis=0)
                            after = x[gi,si+1,:,:,fi,ti][:,use].mean(axis=0)
                            manual[gi,fj] = (after-before).mean()
                            responses.append(dict(role=role,ensemble=role,cohort=COHORT,gcm=gcm,
                                scenario=scenario,threshold_c=threshold,en_zone=zone,family=FAMILIES[fi],
                                sites=int(use.sum()),baseline_exposure_d=float(before.mean()),
                                future_exposure_d=float(after.mean()),change_d=float(manual[gi,fj]),
                                fraction_sites_increasing=float((after>before).mean())))
                    np.testing.assert_allclose(matrix,manual,atol=1e-10,rtol=1e-12)
                    matrix_error = max(matrix_error,float(np.max(np.abs(matrix-manual))))
                    parts = heat_factorial_components(matrix)
                    ss_error = max(ss_error,abs(sum(parts[c+'_ss'] for c in COMPONENTS)-parts['total_ss']))
                    sd_error = max(sd_error,abs(sum(parts[c+'_sd_d']**2 for c in COMPONENTS)-parts['ensemble_sd_d']**2))
                    np.testing.assert_allclose(sum(parts[c+'_sd_d']**2 for c in COMPONENTS),
                        parts['ensemble_sd_d']**2,atol=1e-10,rtol=1e-12)
                    partitions.append(dict(role=role,ensemble=role,cohort=COHORT,scenario=scenario,
                        threshold_c=threshold,en_zone=zone,sites=int(use.sum()),gcms=len(GCMS),models=len(families),
                        dominant_component=max(COMPONENTS,key=lambda c:parts[c+'_ss']) if parts['shares_defined'] else 'none',**parts))
    gcms, parts = pd.DataFrame(responses), pd.DataFrame(partitions)
    ensemble = _ensemble_means(gcms)
    # Compare directly to the prior saved scalar regional calculations, never
    # substituting an expanded beta-pair support or relabeling a larger ensemble.
    check_gcms = gcms[gcms.role.eq('three_models')].assign(cohort='all_five_heat_complete')
    check_ensemble = ensemble[ensemble.role.eq('three_models')].assign(cohort='all_five_heat_complete')
    keys = ['scenario','family','cohort','en_zone','threshold_c']
    gcm_check = _compare_source(check_gcms,pd.read_csv(files['heat_gcm_responses.csv']),['gcm',*keys],
        ['sites','baseline_exposure_d','future_exposure_d','change_d','fraction_sites_increasing'])
    ensemble_check = _compare_source(check_ensemble,pd.read_csv(files['heat_ensemble_responses.csv']),keys,
        ['sites','baseline_exposure_d','future_exposure_d','change_d','change_gcm_min_d','change_gcm_max_d',
         'fraction_sites_increasing','increasing_gcms','decreasing_gcms'])
    composition = _sensitivity(parts,'three_models','beta_pair','three_minus_pair_')
    if not composition.sites.eq(composition.comparison_sites).all():
        raise AssertionError('Composition comparison changed the complete-location support')
    leaders, counts = _hotspots(gcms)
    tables = dict(regional_gcm_responses=gcms,regional_ensemble_responses=ensemble,
        factorial_components=parts,composition_sensitivity=composition,regional_support=pd.DataFrame(coverage),
        site_support=sites,hotspot_leaders=leaders,hotspot_counts=counts)
    out.mkdir(parents=True,exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(out/(name+'.csv'),index=False)
    np.savez_compressed(out/'heat_exposure_arrays.npz',exposure_d=raw,period_means_d=x.mean(axis=2),
        change_d=changes,weather_cell=cells,
        families=FAMILIES,gcms=GCMS,periods=PERIODS,thresholds_c=THRESHOLDS,
        used_three_models=common,used_beta_pair=common)
    with np.load(out/'heat_exposure_arrays.npz',allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive['exposure_d'],raw)
        np.testing.assert_array_equal(archive['period_means_d'],x.mean(axis=2))
        np.testing.assert_array_equal(archive['change_d'],changes)
    source_hashes = {str(p.resolve()):sha(p) for p in [*files.values(),Path(__file__),
        Path(__file__).with_name('three_model_config.py'),Path(__file__).with_name('heat_partition.py'),
        Path(__file__).with_name('climate.py')]}
    output_hashes = {str(p.resolve()):sha(p) for p in [*[out/(name+'.csv') for name in tables],out/'heat_exposure_arrays.npz']}
    role_summaries = {}
    for role in ROLES:
        rows = []
        for scenario in PERIODS[1:]:
            q = parts[parts.role.eq(role)&parts.threshold_c.eq(30)&parts.scenario.eq(scenario)]
            europe, regional = q[q.en_zone.eq('all')].iloc[0], q[q.en_zone.ne('all')]
            rows.append(dict(scenario=scenario,europe={key:europe[key] for key in
                ['grand_mean_d','ensemble_sd_d','ensemble_range_d','dominant_component',
                 *[c+'_share' for c in COMPONENTS],*[c+'_sd_d' for c in COMPONENTS]]},
                regional_dominance=regional.groupby('dominant_component').size().to_dict(),
                regional_ranges={key:[float(regional[key].min()),float(regional[key].max())]
                    for key in ['ensemble_sd_d','ensemble_range_d',*[c+'_share' for c in COMPONENTS]]}))
        role_summaries[role] = rows
    summary = dict(complete=True,estimand='Equal-location regional mean future-minus-historical Tmax-threshold exposure change (days)',
        period_years=dict(historical='1995–2014',future='2041–2060'),years_per_period=x.shape[2],
        families=FAMILIES,beta_pair_families=BETA_PAIR,gcms=GCMS,thresholds_c=THRESHOLDS,primary_threshold_c=30.,
        total_sites=len(sites),primary_sites=int(common.sum()),fixed_composition_support_sites=int(common.sum()),
        beta_pair_available_sites=int(pair_complete.sum()),primary_30c=role_summaries['three_models'],
        beta_pair_30c=role_summaries['beta_pair'],
        hotspot_counts_30c=counts[counts.threshold_c.eq(30)].to_dict('records'),
        method='Exact balanced crossed GCM × phenology-model sums of squares recomputed from selected-family regional means',
        absolute_spread='Population SD=sqrt(total_SS/(G*M)); component SD=sqrt(component_SS/(G*M)); component SD squares sum to total variance',
        interpretation='Descriptive finite tested ensemble only; no independent-model ANOVA or probabilistic total uncertainty',
        limitations=['Beta + MLP shares the fitted beta backbone.',
            'Regional averaging precedes decomposition; these are not averages of site-level shares.',
            'Complete support requires every GCM, period, year and threshold; unresolved windows remain missing.',
            'Flowering-proxy-to-milk exposure does not establish female silking, injury or yield loss.',
            'Sowing dates, fitted parameters and historical reference-climate predictors remain fixed.'],
        source_sha256=source_hashes,output_sha256=output_hashes)
    write_json(out/'summary.json',summary)
    output_hashes = dict(output_hashes,**{str((out/'summary.json').resolve()):sha(out/'summary.json')})
    proof = dict(complete=True,source_sha256=source_hashes,output_sha256=output_hashes,
        checks=dict(axis_identities=dict(passed=True,shape=list(x.shape),selected_source_indices=[0,1,3],
                axes=['GCM','period','year','weather_cell','family','threshold'],metadata_and_site_order_exact=True),
            support=dict(passed=True,primary_sites=int(common.sum()),comparison_sites=int(common.sum()),
                identical_locations=True,recomputed_from_every_annual_value=True),
            missing_preserved=dict(passed=True,source_missing_cells=int(np.isnan(raw).sum()),
                selected_output_missing_cells=int(np.isnan(raw).sum()),no_imputation=True),
            period_differences=dict(passed=True,all_cells_checked=True,max_absolute_difference=period_error),
            regional_axis_order=dict(passed=True,matrices_checked=len(parts),max_absolute_difference=matrix_error),
            source_regional_gcm_responses=gcm_check,source_regional_ensemble_responses=ensemble_check,
            factorial_identity=dict(passed=True,matrices_checked=len(parts),max_absolute_difference=ss_error),
            component_sd_square_identity=dict(passed=True,matrices_checked=len(parts),max_absolute_difference=sd_error),
            fixed_support_composition=dict(passed=True,comparisons=len(composition),site_counts_identical=True)),
        numerical_tolerance=dict(atol=1e-10,rtol=1e-12))
    write_json(out/'verification.json',proof)
    return tables


def build_all(*, source=SOURCE, out=OUT, force=False):
    """Rebuild the inexpensive deterministic evidence without fitting or sampling."""
    prepare(source=source,out=out)
    return dict(complete=True,output=str(out),summary=json.loads((Path(out)/'summary.json').read_text()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=SOURCE)
    parser.add_argument('--out',type=Path,default=OUT)
    args = parser.parse_args()
    print(json.dumps(build_all(source=args.source,out=args.out),indent=2))
