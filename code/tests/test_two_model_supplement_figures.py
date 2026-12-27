"""Publication guards against changing the saved two-model estimands."""
import importlib

import pandas as pd
import pytest


def test_location_distribution_rejects_means_from_a_different_cohort():
    module = importlib.import_module('research.earths_future_revision.two_model_supplement_figures')
    local = pd.DataFrame([
        dict(protocol=p, threshold_c=30, outcome=o, location_id=i,
             linear_mae=a, mlp_mae=b, nseq=n)
        for p in ['spatial', 'temporal_2011']
        for o in ['flowering', 'milk', 'duration']
        for i, a, b, n in [('one', 2., 1., 100), ('two', 4., 3., 1)]])
    scores = pd.DataFrame([
        dict(protocol=p, threshold_c=30, outcome=o, metric='mae_days',
             family=f, value=v, low=v-.2, high=v+.2)
        for p in ['spatial', 'temporal_2011']
        for o in ['flowering', 'milk', 'duration']
        for f, v in [('T', 3.), ('linear_MLP', 2.)]])
    displayed, means = module.location_errors(dict(location_errors=local, exposure_scores=scores))
    assert len(displayed) == 12
    assert set(means.family) == {'T', 'linear_MLP'}
    scores.loc[scores.family.eq('T'), 'value'] = 202/101
    with pytest.raises(ValueError, match='location'):
        module.location_errors(dict(location_errors=local, exposure_scores=scores))


def test_attribution_rejects_unsigned_or_unpaired_component_totals():
    module = importlib.import_module('research.earths_future_revision.two_model_supplement_figures')
    summary = pd.DataFrame([
        dict(protocol='spatial', threshold_c=30, en_zone='all', metric=m,
             value=v, low=v-.1, high=v+.1, sequences=7, locations=3)
        for m, v in [('timing', -.2), ('duration', .7), ('total', .5),
                     ('duration_minus_timing', .9)]])
    support = pd.DataFrame([dict(protocol='spatial', threshold_c=30, en_zone='all',
        scored_sequences=8, eligible_sequences=7, scored_locations=4, eligible_locations=3)])
    selected, retained = module.attribution_tables(dict(attribution_summary=summary, attribution_support=support))
    assert selected.loc[selected.metric.eq('timing'), 'value'].iloc[0] == -.2
    assert retained.eligible_sequences.iloc[0] == 7
    summary.loc[summary.metric.eq('timing'), 'value'] = .2
    with pytest.raises(ValueError, match='signed'):
        module.attribution_tables(dict(attribution_summary=summary, attribution_support=support))


@pytest.mark.parametrize('metric', ['gain_days', 'gain_percent'])
def test_threshold_table_must_reconcile_with_unrounded_paired_gains(metric):
    from research.earths_future_revision.two_model_supplement_figures import _historical_thresholds
    shared = dict(protocol='spatial', threshold_c=35, outcome='exposure')
    scores = pd.DataFrame([
        dict(**shared, family=family, metric='mae_days', value=mae)
        for family, mae in [('T', .1597), ('linear_MLP', .0895)]])
    gains = pd.DataFrame([
        dict(**shared, metric='gain_days', value=.0702),
        dict(**shared, metric='gain_percent', value=100*.0702/.1597)])
    tables = dict(exposure_scores=scores, exposure_gains=gains)
    _, errors = _historical_thresholds(tables)
    assert errors.loc[('spatial', 35), 'linear_MLP'] == .0895
    gains.loc[gains.metric.eq(metric), 'value'] += .001
    with pytest.raises(ValueError, match='reconcile'):
        _historical_thresholds(tables)
