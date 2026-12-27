"""Calendar exclusions must follow source provenance, not prediction errors."""

import pandas as pd

from research.iowa_beta_qc.calendar_qc import exclusion_reason

def test_identified_r5_and_linked_calendar_conflicts_are_excluded():
    frame = pd.DataFrame(dict(source=['C2D2'] * 4, source_locator=[
        'ID=632534;csv_line=50032', 'ID=635499;csv_line=52940',
        'ID=2515978;csv_line=135714', 'ID=633259;csv_line=50754']))
    reason = exclusion_reason(frame)
    assert reason.iloc[0] == 'R5_assessment_13_days_after_sowing'
    assert reason.iloc[1:].eq('provider_planting_year_shift_calendar_conflict').all()

def test_other_observations_and_dwd_ids_are_retained():
    frame = pd.DataFrame(dict(source=['C2D2', 'DWD'],
        source_locator=['ID=123;csv_line=2', 'ID=632534;csv_line=50032']))
    assert exclusion_reason(frame).eq('').all()

def test_missing_source_provenance_stops_automatic_exclusion():
    import pytest
    with pytest.raises(ValueError, match='source_locator'):
        exclusion_reason(pd.DataFrame(dict(source=['C2D2'])))
