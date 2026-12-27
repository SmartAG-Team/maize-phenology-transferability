"""Coastal-cell nearest EnZ assignment preserves direct coverage and provenance."""

import numpy as np

import pandas as pd

def test_coastal_cell_uses_nearest_polygon_and_preserves_original_coverage():
    from observations.environmental_zones import assign_en_zones
    cells = pd.DataFrame(dict(weather_cell=['coastal','interior','missing'],
        weather_latitude=[54.7,50.,np.nan], weather_longitude=[8.6,10.,8.6], zone=[1,2,3]))
    result, _ = assign_en_zones(cells)
    assert result.en_zone.tolist()[:2] == ['ATN','CON']
    coast, interior, missing = [result.iloc[i] for i in range(3)]
    assert coast.en_zone_status == 'assigned'
    assert coast.en_zone_original_status == 'no_coverage'
    assert coast.en_zone_assignment == 'nearest_polygon'
    assert coast.en_zone_match_count == 0
    assert 0 < coast.en_zone_distance_m < 10000
    assert coast.en_stratum.startswith('ATN')
    assert interior.en_zone_assignment == 'polygon'
    assert interior.en_zone_distance_m == 0
    assert missing.en_zone_status == 'invalid_coordinates'
    assert missing.en_zone == '' and np.isnan(missing.en_zone_distance_m)
    assert result.zone.tolist() == [1,2,3]
