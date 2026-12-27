"""Independent checks of the author-selected climate ensemble and exports."""
import json

import numpy as np
import pandas as pd
import pytest

from research.earths_future_revision import three_model_climate as climate


def frozen_source(folder, exposure_scale=1.):
    folder.mkdir()
    x = np.empty((5, 3, 2, 5, 5, 3), float)
    for g in range(5):
        for s in range(5):
            for f in range(5):
                for t, scale in enumerate([1.5, 1., .5]):
                    baseline = (1 + .1*f + .3*s)*scale
                    x[g, 0, :, s, f, t] = baseline
                    x[g, 1, :, s, f, t] = baseline + (2 + .4*g + .2*f + s)*scale
                    x[g, 2, :, s, f, t] = baseline + (3 + .6*g + .3*f + .5*s)*scale
    x *= exposure_scale
    x[0, 0, 0, 4, 0] = np.nan
    x[1, 2, 1, 3, 1] = np.nan
    cells = np.array(list('abcde'))
    zones = np.array(['ATN', 'ATN', 'MDS', 'MDS', 'MDS'])
    np.savez_compressed(folder/'heat_exposure_arrays.npz', exposure_d=x,
        weather_cell=cells, families=climate.SOURCE_FAMILIES, gcms=climate.GCMS,
        periods=climate.PERIODS, thresholds_c=climate.THRESHOLDS)
    support = np.isfinite(x).all(axis=(0, 1, 2, 5))
    sites = pd.DataFrame(dict(weather_cell=cells, en_zone=zones))
    sites['heat_complete_all_five'] = support.all(axis=1)
    sites['heat_complete_four'] = support[:, 1:].all(axis=1)
    for i, family in enumerate(climate.SOURCE_FAMILIES):
        sites['heat_complete_'+family] = support[:, i]
    sites.to_csv(folder/'heat_site_support.csv', index=False)
    rows = []
    for zone in ['all', 'ATN', 'MDS']:
        use = support.all(axis=1) & ((zones == zone) if zone != 'all' else True)
        for gi, gcm in enumerate(climate.GCMS):
            for pi, scenario in enumerate(climate.PERIODS[1:], 1):
                for fi, family in enumerate(climate.SOURCE_FAMILIES):
                    for ti, threshold in enumerate(climate.THRESHOLDS):
                        before = x[gi, 0, :, :, fi, ti][:, use].mean(axis=0)
                        after = x[gi, pi, :, :, fi, ti][:, use].mean(axis=0)
                        rows.append(dict(gcm=gcm, scenario=scenario, family=family,
                            cohort='all_five_heat_complete', en_zone=zone, threshold_c=threshold,
                            sites=int(use.sum()), baseline_exposure_d=before.mean(),
                            future_exposure_d=after.mean(), change_d=(after-before).mean(),
                            fraction_sites_increasing=(after>before).mean()))
    responses = pd.DataFrame(rows)
    responses.to_csv(folder/'heat_gcm_responses.csv', index=False)
    ensemble = responses.groupby(['scenario','family','cohort','en_zone','threshold_c']).agg(
        sites=('sites','first'), baseline_exposure_d=('baseline_exposure_d','mean'),
        future_exposure_d=('future_exposure_d','mean'), change_d=('change_d','mean'),
        change_gcm_min_d=('change_d','min'), change_gcm_max_d=('change_d','max'),
        fraction_sites_increasing=('fraction_sites_increasing','mean'),
        increasing_gcms=('change_d',lambda v: int((v>0).sum())),
        decreasing_gcms=('change_d',lambda v: int((v<0).sum()))).reset_index()
    ensemble.to_csv(folder/'heat_ensemble_responses.csv', index=False)
    return x


def test_selected_ensemble_recomputes_fixed_support_and_exact_composition(tmp_path):
    source, out = tmp_path/'source', tmp_path/'out'
    original = frozen_source(source)
    tables = climate.prepare(source=source, out=out)
    q = tables['factorial_components']
    q = q[q.en_zone.eq('all') & q.scenario.eq('ssp245') & q.threshold_c.eq(30)].set_index('role')
    assert set(q.index) == {'three_models', 'beta_pair'}
    assert q.sites.tolist() == [3, 3]
    assert q.loc['three_models', 'grand_mean_d'] == pytest.approx(4 + 1/15)
    assert q.loc['beta_pair', 'grand_mean_d'] == pytest.approx(4.2)
    for _, row in q.iterrows():
        assert sum(row[c+'_ss'] for c in climate.COMPONENTS) == pytest.approx(row.total_ss)
        assert sum(row[c+'_sd_d']**2 for c in climate.COMPONENTS) == pytest.approx(row.ensemble_sd_d**2)
    composition = tables['composition_sensitivity']
    one = composition[composition.en_zone.eq('all') & composition.scenario.eq('ssp245')
                      & composition.threshold_c.eq(30)].iloc[0]
    assert one.three_minus_pair_grand_mean_d == pytest.approx(-2/15)
    assert one.sites == one.comparison_sites
    # A fourth location is available to the pair; it must remain excluded.
    assert tables['site_support'].heat_complete_beta_pair.sum() == 4
    assert tables['site_support'].used_beta_pair.sum() == 3
    with np.load(out/'heat_exposure_arrays.npz', allow_pickle=False) as a:
        assert a['families'].tolist() == list(climate.FAMILIES)
        np.testing.assert_array_equal(a['exposure_d'], original[:, :, :, :, [0,1,3]])
        period_means = original[:, :, :, :, [0,1,3]].mean(axis=2)
        np.testing.assert_array_equal(a['period_means_d'], period_means)
        np.testing.assert_array_equal(a['change_d'], period_means[:,1:]-period_means[:,:1])
    assert not any('residual_RF' in c or 'transformer' in c for c in tables['site_support'].columns)
    assert set(tables['regional_gcm_responses'].family) == set(climate.FAMILIES)
    summary = json.loads((out/'summary.json').read_text())
    counts = summary['hotspot_counts_30c']
    assert sum(r['leading_combinations'] for r in counts if r['role']=='three_models'
               and r['scenario']=='ssp585') == 15
    proof = json.loads((out/'verification.json').read_text())
    assert proof['checks']['source_regional_gcm_responses']['matched_rows'] > 0
    assert proof['checks']['source_regional_gcm_responses']['max_absolute_difference'] < 1e-10
    assert proof['checks']['missing_preserved']['passed']
    for field in ['source_sha256','output_sha256']:
        for path, digest in proof[field].items():
            assert climate.sha(path) == digest


def test_source_axis_and_reference_changes_are_rejected(tmp_path):
    source = tmp_path/'source'
    frozen_source(source)
    path = source/'heat_gcm_responses.csv'
    table = pd.read_csv(path)
    table.loc[table.family.eq('T'), 'change_d'] += .01
    table.to_csv(path, index=False)
    with pytest.raises(AssertionError):
        climate.prepare(source=source, out=tmp_path/'out')
    assert not (tmp_path/'out'/'verification.json').exists()


def test_reordered_source_family_axis_is_rejected_before_writing(tmp_path):
    source = tmp_path/'source'
    frozen_source(source)
    path = source/'heat_exposure_arrays.npz'
    with np.load(path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    arrays['families'] = arrays['families'][::-1]
    np.savez_compressed(path, **arrays)
    with pytest.raises(ValueError, match='families'):
        climate.prepare(source=source, out=tmp_path/'out')
    assert not (tmp_path/'out').exists()


def test_figure_exports_selected_models_source_proof_and_all_text_12pt(tmp_path):
    from research.earths_future_revision import three_model_climate_figures as figures
    source, out, publication = tmp_path/'source', tmp_path/'out', tmp_path/'publication'
    frozen_source(source, exposure_scale=2.5)
    tables = climate.prepare(source=source, out=out)
    records = figures.build_all(tables=tables, source=source, out=out, publication=publication)
    assert [r['figure'] for r in records] == ['fig7', 'figs6']
    for stem in ['fig7','figs6']:
        receipt = json.loads((publication/'figures'/f'{stem}_verification.json').read_text())
        assert receipt['width_cm'] == 19 and receipt['font_pt'] == 12 and receipt['dpi'] == 300
        assert receipt['all_text_within_canvas'] and receipt['all_text_nonoverlapping']
        assert set(receipt['model_colors']) == set(climate.FAMILIES)
        workbook = pd.read_excel(publication/'figures'/f'{stem}.xlsx', sheet_name=None)
        text = '\n'.join(frame.to_string() for frame in workbook.values())
        assert 'residual_RF' not in text and 'thermal_transformer' not in text
        for path, digest in receipt['source_files'].items():
            assert climate.sha(path) == digest
