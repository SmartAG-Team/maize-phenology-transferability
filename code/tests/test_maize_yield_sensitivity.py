import numpy as np

from research.earths_future_revision.yield_sensitivity import heat_dose


def test_heat_dose_weights_boundary_days_and_temperature_excess():
    maximum = np.array([[27, 33, 37], [27, 33, 37], [31, 28, 29]])
    actual = heat_dose(maximum, [0.5, 0.5, 0], [2.25, 0.5, 3])
    np.testing.assert_allclose(actual, [6, np.nan, 2], equal_nan=True)
