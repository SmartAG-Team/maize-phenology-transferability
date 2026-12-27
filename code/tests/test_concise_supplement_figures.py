"""Guard the saved estimands when selecting concise publication panels."""
import importlib

import pandas as pd
import pytest


def _module():
    return importlib.import_module(
        'research.earths_future_revision.concise_supplement_figures')


def test_composition_keeps_saved_date_operator_and_30_degree_window_contrasts():
    module = _module()
    scores = pd.read_csv(module.EVIDENCE / 'source_balance/evaluation_scores.csv')
    selected = module.select_composition(scores)
    date = selected[(selected.outcome == 'phenology') &
                    (selected.protocol == 'temporal_2011') &
                    (selected.method == 'record')].iloc[0]
    heat = selected[(selected.outcome == 'exposure') &
                    (selected.protocol == 'spatial') &
                    (selected.method == 'record')].iloc[0]
    # Using benchmark occupancy errors here reverses the temporal date contrast.
    assert date.error_policy == 'common_date'
    assert date.value == pytest.approx(0.088613, abs=0.000001)
    assert heat.threshold_c == 30
    assert heat.value == pytest.approx(-0.016438, abs=0.000001)
    assert len(selected) == 28


def test_accounting_preserves_sparse_regional_support_instead_of_imputing():
    module = _module()
    source = pd.read_csv(module.EVIDENCE / 'timing_exposure/contribution_summary.csv')
    selected = module.select_accounting(source)
    nemoral = selected[(selected.protocol == 'temporal_2011') &
                       (selected.en_zone == 'NEM') &
                       (selected.metric == 'abs_duration')].iloc[0]
    southern = selected[(selected.protocol == 'model_spread') &
                        (selected.en_zone == 'MDS') &
                        (selected.metric == 'abs_duration')].iloc[0]
    assert nemoral.observation_locations == 2
    assert nemoral.sequences == 5
    assert nemoral.low == 0
    assert southern.value == pytest.approx(3.711803, abs=0.000001)
    assert len(selected) == 66


def test_accounting_rejects_duplicate_saved_contrasts():
    module = _module()
    source = pd.read_csv(module.EVIDENCE / 'timing_exposure/contribution_summary.csv')
    repeated = source[(source.protocol == 'model_spread') &
                      (source.threshold_c == 30) &
                      (source.ensemble == 'all_five')].iloc[[0]]
    with pytest.raises(ValueError, match='unique'):
        module.select_accounting(pd.concat([source, repeated], ignore_index=True))
