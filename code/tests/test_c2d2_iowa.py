import pandas as pd

import pytest

def source_row(**changes):
    result = dict(ID='1', RecordGroupID='100', RecordType='Eval', CountryFinal='FR',
        Grid10km='10kmE400N300', CropCultivarRaw='A', TrialYearRaw='2019',
        PlantDateFinal='2019-04-01', GSDateFinal='2019-06-01')
    return result | changes

def test_maximum_overrides_mean_and_secondary_maximum_is_used():
    from observations.stage_harmonization import derive_stage
    value = derive_stage(dict(RecordType='Eval', CropStageMaxEvalFinal='85',
        CropStageMaxEval2Final='87', CropStageMeanEvalRaw='75', CropStageMajorEvalFinal='75'))
    assert value.value == 87 and value.priority == 1
    assert value.source == 'CropStageMaxEval2Final'

def test_single_mean_precedes_majority_when_no_maximum_exists():
    from observations.stage_harmonization import derive_stage
    value = derive_stage(dict(RecordType='Eval', CropStageMeanEvalRaw='14', CropStageMajorEvalFinal='15'))
    assert value.value == 14 and value.source == 'CropStageMeanEvalRaw'

def test_mean_range_uses_reported_majority_point():
    from observations.stage_harmonization import derive_stage
    value = derive_stage(dict(RecordType='Eval', CropStageMeanEvalRaw='59-61', CropStageMajorEvalFinal='61'))
    assert value.value == 61 and value.source == 'CropStageMajorEvalFinal'

def test_application_does_not_receive_future_evaluation_maximum():
    from observations.stage_harmonization import derive_stage
    value = derive_stage(dict(RecordType='App', CropStageMaxEvalFinal='87', CropStageAppFinal='14'))
    assert value.value == 14 and value.source == 'CropStageAppFinal'

def test_planting_rows_supply_context_not_future_stage_observations():
    from observations.stage_harmonization import derive_stage
    assert derive_stage(dict(RecordType='Planting', GSFinal='0', CropStageMaxEvalFinal='87')) is None

def test_zero_is_a_valid_recorded_stage():
    from observations.stage_harmonization import derive_stage
    assert derive_stage(dict(RecordType='Eval', CropStageMaxEvalFinal='0', CropStageMeanEvalRaw='14')).value == 0

@pytest.mark.parametrize('bbch,label', [(0, 'PRE'), (9, 'VE'), (13, 'V1'), (16, 'V4'),
    (36, 'V14'), (53, 'VT'), (63, 'R1'), (71, 'R2'), (75, 'R3'), (83, 'R4'),
    (85, 'R5'), (87, 'R6'), (99, 'POST')])
def test_crosswalk_retains_flags_for_point_proxies(bbch, label):
    from observations.stage_harmonization import map_iowa
    result = map_iowa(bbch)
    assert result['label'] == label
    assert result['conversion_flag']

def test_forward_chronology_is_separate_for_each_planting_season():
    from observations.stage_harmonization import prepare
    a = source_row(CropStageMaxEvalFinal='75')
    b = dict(a, ID='2', GSDateFinal='2019-06-10', CropStageMaxEvalFinal='14')
    c = dict(a, ID='3', TrialYearRaw='2020', PlantDateFinal='2020-04-01',
        GSDateFinal='2020-06-01', CropStageMaxEvalFinal='14')
    result = prepare(pd.DataFrame([a, b, c]))
    assert result['observations'].CropStage.tolist() == ['R3', 'R3', 'V2']
    assert result['daily_audit'].monotonic_adjusted.tolist() == [False, True, False]
    assert len(result['source_audit']) == 3

def test_daily_maximum_priority_does_not_mix_source_statistics():
    from observations.stage_harmonization import prepare
    a = source_row(CropStageMaxEvalFinal='14')
    b = dict(a, ID='2', CropStageMaxEvalFinal='', CropStageMeanEvalRaw='75')
    result = prepare(pd.DataFrame([a, b]))
    assert result['daily_audit'].BBCH_selected.tolist() == [14]
    assert len(result['source_audit']) == 2

def test_missing_locations_are_retained_and_undated_stages_remain_in_audit():
    from observations.stage_harmonization import prepare
    a = source_row(CropStageMaxEvalFinal='14')
    a['Grid10km'] = ''
    b = dict(a, ID='2', GSDateFinal='')
    result = prepare(pd.DataFrame([a, b]))
    assert len(result['observations']) == 1
    assert result['observations'].lat.isna().all()
    assert len(result['unresolved']) == 1
    assert len(result['source_audit']) == 2

def test_dwd_sources_keep_all_dates_and_explicit_source_labels():
    from observations.stage_harmonization import prepare_dwd, combine
    dates = pd.DataFrame(dict(label_id=['a', 'b'], unit=['unit'] * 2, head=[0, 3], observed=[10., 70.]))
    units = pd.DataFrame(dict(unit=['unit'], site=['location'], year=[2019],
        sowing_date=['2019-04-01'], latitude=[51.5], longitude=[11.7]))
    dwd = prepare_dwd(dates, units)
    c2 = __import__('observations.stage_harmonization', fromlist=['prepare']).prepare(
        pd.DataFrame([source_row(CropStageMaxEvalFinal='75')]))
    result = combine(dwd, c2)
    assert result.columns.tolist() == ['site', 'lat', 'lon', 'year', 'planting_date', 'observation_date', 'stage', 'source']
    assert result.source.value_counts().to_dict() == {'DWD': 2, 'C2D2': 1}
    assert dwd['observations'].CropStage.tolist() == ['VE', 'R1']

def test_missing_metadata_is_recovered_only_from_unambiguous_original_groups():
    from observations.stage_harmonization import prepare
    a = source_row(CropStageMaxEvalFinal='14', Grid10km='', PlantDateFinal='')
    b = source_row(ID='2', CropStageMaxEvalFinal='15', GSDateFinal='2019-06-10')
    result = prepare(pd.DataFrame([a, b]))
    assert result['observations'].planting_date.tolist() == ['2019-04-01', '2019-04-01']
    assert result['observations'].lat.notna().all()
    assert result['source_audit'].Grid10km.tolist() == ['', '10kmE400N300']
    assert result['source_audit'].location_recovered_from_group.tolist() == [True, False]

def test_first_stage_rule_keeps_earliest_date_by_source_site_and_year():
    from observations.stage_harmonization import first_stage_records
    rows = pd.DataFrame(dict(source=['DWD', 'DWD', 'C2D2', 'DWD'], site=['s'] * 4,
        year=[2020, 2020, 2020, 2021], stage=['R1'] * 4,
        observation_date=['2020-07-10', '2020-07-01', '2020-07-20', '2021-07-15'],
        planting_date=['2020-04-10', '2020-04-01', '2020-04-01', '2021-04-01']))
    result = first_stage_records(rows)
    kept = result[result.retained_first_stage]
    assert len(kept) == 3
    assert kept.loc[kept.source.eq('DWD') & kept.year.eq(2020), 'observation_date'].tolist() == ['2020-07-01']
    assert result.loc[0, 'earliest_stage_date'] == '2020-07-01'

def test_final_observations_exclude_pre_post_and_v10_to_v18_without_relabelling():
    from observations.stage_harmonization import first_stage_records
    stages = ['PRE', 'VE', *[f'V{i}' for i in range(1, 19)], 'VT', *[f'R{i}' for i in range(1, 7)], 'POST', 'R1']
    rows = pd.DataFrame(dict(source='C2D2', site='s', year=2020, stage=stages,
        observation_date=pd.date_range('2020-04-01', periods=len(stages)).strftime('%Y-%m-%d'),
        planting_date='2020-03-20'))
    result = first_stage_records(rows)
    assert 'retained_observation' in result.columns
    assert result.loc[result.retained_observation, 'stage'].tolist() == [
        'VE', *[f'V{i}' for i in range(1, 10)], 'VT', *[f'R{i}' for i in range(1, 7)]]
    assert result.stage.tolist() == stages
    assert result.stage_excluded.sum() == 11
    assert result.loc[result.retained_observation & result.stage.eq('R1'), 'observation_date'].tolist() == ['2020-04-22']

def test_sowing_window_filters_whole_observations_at_calendar_boundaries():
    from observations.stage_harmonization import first_stage_records
    dates = ['2020-02-29', '2020-03-01', '2020-07-31', '2020-08-01', '2019-03-01', '2019-07-31', '']
    rows = pd.DataFrame(dict(source='C2D2', site=[f's{i}' for i in range(len(dates))],
        year=2020, stage='R1', observation_date='2020-09-01', planting_date=dates))
    result = first_stage_records(rows)
    assert result.retained_observation.tolist() == [False, True, True, False, True, True, True]
    assert result.planting_date.tolist() == dates
    assert result.sowing_date_outside_window.tolist() == [True, False, False, True, False, False, False]
