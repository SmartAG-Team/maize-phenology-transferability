"""Hand-derived checks for finite heat-response ensemble decomposition."""
import numpy as np
import pytest
import pandas as pd
import json

from research.earths_future_revision import heat_partition as heat


def test_additive_matrix_separates_gcm_and_phenology_without_interaction():
    # Grand mean 3.5, row effects ±1.5, column effects -1,0,1.
    answer = heat.heat_factorial_components(np.array([[1., 2., 3.], [4., 5., 6.]]))
    assert answer['gcm_ss'] == pytest.approx(13.5)
    assert answer['phenology_ss'] == pytest.approx(4.)
    assert answer['interaction_ss'] == pytest.approx(0.)
    assert answer['total_ss'] == pytest.approx(17.5)
    assert answer['ensemble_sd_d'] == pytest.approx(np.sqrt(17.5 / 6))
    assert answer['ensemble_range_d'] == pytest.approx(5.)


def test_pure_interaction_matrix_does_not_disappear_into_main_effects():
    answer = heat.heat_factorial_components(np.array([[1., -1.], [-1., 1.]]))
    assert answer['gcm_ss'] == pytest.approx(0.)
    assert answer['phenology_ss'] == pytest.approx(0.)
    assert answer['interaction_ss'] == pytest.approx(4.)
    assert answer['interaction_share'] == pytest.approx(1.)
    assert answer['ensemble_sd_d'] == pytest.approx(1.)


def test_constant_ensemble_has_zero_spread_and_explicitly_undefined_fractions():
    answer = heat.heat_factorial_components(np.full((5, 4), 3.))
    assert answer['ensemble_sd_d'] == 0.
    assert answer['ensemble_range_d'] == 0.
    assert not answer['shares_defined']
    assert [answer[n + '_share'] for n in heat.COMPONENTS] == [0., 0., 0.]


def test_absolute_component_sd_values_reconstruct_ensemble_variance():
    answer = heat.heat_factorial_components(np.array([[1., 2., 5.], [2., 3., 7.]]))
    assert sum(answer[n + '_sd_d'] ** 2 for n in heat.COMPONENTS) == pytest.approx(
        answer['ensemble_sd_d'] ** 2)


def test_missing_factor_cell_is_rejected_instead_of_silently_unbalancing():
    with pytest.raises(ValueError, match='finite'):
        heat.heat_factorial_components(np.array([[1., np.nan], [2., 3.]]))


def test_period_changes_use_separate_period_means_and_preserve_axes():
    exposure = np.zeros((2, 3, 2, 3, 2, 1))
    exposure[:, 0] = 2.
    exposure[:, 1] = 5.
    exposure[:, 2] = 7.
    exposure[1, 1, :, 2, 1, 0] = [9., 11.]
    answer = heat.heat_period_changes(exposure)
    assert answer.shape == (2, 2, 3, 2, 1)
    assert answer[1, 0, 2, 1, 0] == 8.
    assert answer[0, 0, 0, 0, 0] == 3.
    assert answer[0, 1, 0, 0, 0] == 5.


def test_any_missing_year_or_threshold_excludes_its_model_from_complete_support():
    exposure = np.ones((2, 3, 2, 4, 3, 3))
    exposure[0, 0, 1, 0, 0, 2] = np.nan
    exposure[1, 2, 0, 1, 1, 0] = np.nan
    support = heat.heat_complete_support(exposure)
    assert support.shape == (4, 3)
    np.testing.assert_array_equal(support[:, 0], [False, True, True, True])
    np.testing.assert_array_equal(support[:, 1], [True, False, True, True])
    assert support[:, 2].all()
    # All-five vs four analogues must use exactly the smaller common cohort.
    np.testing.assert_array_equal(support.all(axis=1), [False, False, True, True])
    np.testing.assert_array_equal(support[:, 1:].all(axis=1), [True, False, True, True])


def test_missing_other_pathway_does_not_impute_or_invalidate_available_change():
    exposure = np.ones((2, 3, 2, 2, 2, 1))
    exposure[:, 1] = 4.
    exposure[0, 2, 0, 1, 0, 0] = np.nan
    answer = heat.heat_period_changes(exposure)
    assert answer[0, 0, 1, 0, 0] == 3.
    assert np.isnan(answer[0, 1, 1, 0, 0])
    assert not heat.heat_complete_support(exposure)[1, 0]


def test_regional_matrix_retains_gcm_model_axis_order_and_equal_location_weights():
    changes = np.zeros((3, 2, 4, 5, 2))
    for g in range(3):
        for s in range(4):
            for f in range(5):
                changes[g, 1, s, f, 1] = 100 * g + 10 * s + f
    answer = heat.regional_matrix(changes, 1, 1, [True, False, True, False], [4, 1])
    assert answer.shape == (3, 2)
    np.testing.assert_allclose(answer, [[14., 11.], [114., 111.], [214., 211.]])


def test_fixed_support_model_comparison_does_not_mix_geographic_expansion():
    changes = np.zeros((2, 2, 3, 3, 1))
    changes[:, :, 2, :, :] = 100.
    common = [True, True, False]
    five = heat.regional_matrix(changes, 0, 0, common, [0, 1, 2])
    four = heat.regional_matrix(changes, 0, 0, common, [1, 2])
    expanded = heat.regional_matrix(changes, 0, 0, [True] * 3, [1, 2])
    assert heat.heat_factorial_components(five)['grand_mean_d'] == 0.
    assert heat.heat_factorial_components(four)['grand_mean_d'] == 0.
    assert heat.heat_factorial_components(expanded)['grand_mean_d'] == pytest.approx(100 / 3)


@pytest.mark.parametrize('mask', [[False, False], [True, True]])
def test_regional_matrix_rejects_empty_or_nonfinite_common_support(mask):
    changes = np.ones((2, 2, 2, 2, 1))
    changes[0, 0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match='finite'):
        heat.regional_matrix(changes, 0, 0, mask, [0, 1])


def _source_fixture(folder):
    """Small frozen archive with different model and geographic sensitivities."""
    folder.mkdir()
    exposure = np.ones((5, 3, 2, 3, 5, 3))
    for g in range(5):
        for s in range(3):
            for f in range(5):
                exposure[g, 1, :, s, f] = 3 + .2 * g + .1 * f + s
                exposure[g, 2, :, s, f] = 4 + .3 * g + .2 * f + s
    exposure[0, 0, 0, 2, 0, :] = np.nan
    exposure[0, 2, 0, 1, 2, :] = np.nan
    cells = ['a', 'b', 'c']
    zones = ['ATN', 'ATN', 'MDS']
    np.savez_compressed(folder / 'heat_exposure_arrays.npz', exposure_d=exposure,
        weather_cell=cells, families=heat.FAMILIES, gcms=heat.GCMS,
        periods=heat.PERIODS, thresholds_c=heat.THRESHOLDS)
    sites = pd.DataFrame(dict(weather_cell=cells, en_zone=zones,
        heat_complete_all_five=[True, False, False], heat_complete_four=[True, False, True]))
    for f, values in zip(heat.FAMILIES, [[True, True, False], [True] * 3,
                                      [True, False, True], [True] * 3, [True] * 3]):
        sites['heat_complete_' + f] = values
    sites.to_csv(folder / 'heat_site_support.csv', index=False)
    rows = []
    for cohort, mask, families in [
        ('all_five_heat_complete', np.array([True, False, False]), range(5)),
        ('four_model_heat_complete', np.array([True, False, True]), range(1, 5))]:
        for zone in ['all', 'ATN', 'MDS']:
            use = mask & ((np.array(zones) == zone) if zone != 'all' else True)
            if not use.any():
                continue
            for g, gcm in enumerate(heat.GCMS):
                for p, scenario in enumerate(heat.PERIODS[1:], 1):
                    for f in families:
                        for t, threshold in enumerate(heat.THRESHOLDS):
                            before = exposure[g, 0, :, :, f, t][:, use].mean(axis=0)
                            after = exposure[g, p, :, :, f, t][:, use].mean(axis=0)
                            rows.append(dict(gcm=gcm, scenario=scenario, family=heat.FAMILIES[f],
                                cohort=cohort, en_zone=zone, threshold_c=threshold, sites=int(use.sum()),
                                baseline_exposure_d=before.mean(), future_exposure_d=after.mean(),
                                change_d=(after-before).mean(), fraction_sites_increasing=float((after > before).mean())))
    gcms = pd.DataFrame(rows)
    gcms.to_csv(folder / 'heat_gcm_responses.csv', index=False)
    means = gcms.groupby(['scenario', 'family', 'cohort', 'en_zone', 'threshold_c']).agg(
        sites=('sites', 'first'), baseline_exposure_d=('baseline_exposure_d', 'mean'),
        future_exposure_d=('future_exposure_d', 'mean'), change_d=('change_d', 'mean'),
        change_gcm_min_d=('change_d', 'min'), change_gcm_max_d=('change_d', 'max'),
        fraction_sites_increasing=('fraction_sites_increasing', 'mean'),
        increasing_gcms=('change_d', lambda x: int((x > 0).sum())),
        decreasing_gcms=('change_d', lambda x: int((x < 0).sum()))).reset_index()
    means.to_csv(folder / 'heat_ensemble_responses.csv', index=False)


def test_prepare_keeps_composition_and_location_sensitivities_distinct_with_hashed_proof(tmp_path):
    source, out = tmp_path / 'source', tmp_path / 'out'
    _source_fixture(source)
    tables = heat.prepare(source=source, out=out)
    part = tables['factorial_components']
    primary = part[(part.role == 'primary_four_expanded') & (part.en_zone == 'all')
                   & (part.scenario == 'ssp245') & (part.threshold_c == 30)].iloc[0]
    assert primary.sites == 2
    assert primary.grand_mean_d == pytest.approx(3.65)
    assert primary.total_ss == pytest.approx(1.85)
    composition = tables['composition_sensitivity']
    same = composition[(composition.en_zone == 'all') & (composition.scenario == 'ssp245')
                       & (composition.threshold_c == 30)].iloc[0]
    assert same.sites == 1
    assert same.all_five_minus_four_grand_mean_d == pytest.approx(-.05)
    support = tables['support_sensitivity']
    expanded = support[(support.en_zone == 'all') & (support.scenario == 'ssp245')
                       & (support.threshold_c == 30)].iloc[0]
    assert expanded.expanded_minus_common_grand_mean_d == pytest.approx(1.)
    proof = json.loads((out / 'verification.json').read_text())
    assert proof['complete']
    assert proof['checks']['source_regional_gcm_responses']['matched_rows'] > 0
    for path, digest in proof['source_sha256'].items():
        assert heat.sha(path) == digest
    for path, digest in proof['output_sha256'].items():
        assert heat.sha(path) == digest


def test_prepare_rejects_changed_axis_identity_before_publishing_evidence(tmp_path):
    source, out = tmp_path / 'source', tmp_path / 'out'
    _source_fixture(source)
    path = source / 'heat_exposure_arrays.npz'
    with np.load(path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    arrays['gcms'] = np.array(heat.GCMS[::-1])
    np.savez_compressed(path, **arrays)
    with pytest.raises(ValueError, match='gcm'):
        heat.prepare(source=source, out=out)
    assert not (out / 'verification.json').exists()


def test_figure_exports_native_size_source_bound_tables_and_checked_text(tmp_path):
    source, out, publication = tmp_path / 'source', tmp_path / 'out', tmp_path / 'publication'
    _source_fixture(source)
    tables = heat.prepare(source=source, out=out)
    answer = heat.build_figure(tables=tables, source=source, out=out, publication=publication)
    assert answer['status'] == 'complete'
    figure_dir = publication / 'figures'
    receipt = json.loads((figure_dir / 'stat_future_heat_verification.json').read_text())
    assert receipt['complete'] and receipt['all_text_within_canvas']
    assert receipt['width_cm'] == 19.
    assert receipt['height_cm'] <= 20.
    assert receipt['font_pt'] == 12 and receipt['dpi'] == 300
    assert (figure_dir / 'stat_future_heat_caption.txt').read_text().startswith('Fig. 7.')
    workbook = pd.ExcelFile(figure_dir / 'stat_future_heat.xlsx')
    assert {'plotted_europe_changes', 'plotted_future_exposure', 'plotted_regional_partition',
            'full_partition', 'composition_sensitivity', 'support_sensitivity', 'site_support', 'metadata'}.issubset(workbook.sheet_names)
    paired = pd.read_excel(workbook, sheet_name='plotted_regional_partition')
    assert set(paired.role) == {'four_on_all_five_support', 'all_five_on_common_support'}
    european = paired[paired.en_zone.eq('all')]
    assert european.sites.tolist() == [1, 1]
    assert set(pd.read_excel(workbook, sheet_name='plotted_europe_changes').role) == {'primary_four_expanded'}
    proof = json.loads((out / 'verification.json').read_text())
    for path, digest in proof['output_sha256'].items():
        assert heat.sha(path) == digest
