"""Hand-counted weather examples catch attribution and boundary mistakes."""
import numpy as np
import pytest


def functions():
    from research.earths_future_revision import timing_exposure as m
    return m.exposure, m.decompose_windows


def test_fractional_days_and_weather_endpoint_are_not_rounded():
    exposure, _ = functions()
    weather = np.array([[20., 35., 35., 20.]])
    np.testing.assert_allclose(exposure(weather, [.5], [2.25], 30), [1.25])
    np.testing.assert_allclose(exposure(weather, [1.5], [4.], 30), [1.5])


def test_pure_shift_has_no_duration_contribution():
    _, decompose = functions()
    out = decompose(np.array([[20., 35., 35., 20., 20.]]), [0.], [2.], [1.], [2.], 30)
    np.testing.assert_allclose(out['total'], [1.])
    np.testing.assert_allclose(out['timing'], [1.])
    np.testing.assert_allclose(out['duration'], [0.])


def test_pure_extension_has_no_timing_contribution():
    _, decompose = functions()
    out = decompose(np.array([[20., 35., 35., 20., 20.]]), [0.], [2.], [0.], [3.], 30)
    np.testing.assert_allclose(out['total'], [1.])
    np.testing.assert_allclose(out['timing'], [0.])
    np.testing.assert_allclose(out['duration'], [1.])


def test_interaction_is_split_symmetrically_and_reversal_changes_sign():
    _, decompose = functions()
    weather = np.array([[20., 35., 35., 20., 20.]])
    # E(0,2)=1, E(1,2)=2, E(0,3)=2, E(1,3)=2.
    out = decompose(weather, [0.], [2.], [1.], [3.], 30)
    np.testing.assert_allclose([out['total'],out['timing'],out['duration']], [[1.],[.5],[.5]])
    reverse = decompose(weather, [1.], [3.], [0.], [2.], 30)
    for key in ['total','timing','duration']:
        np.testing.assert_allclose(reverse[key], -out[key])


@pytest.mark.parametrize('start,end', [([-1.],[2.]),([0.],[5.]),([2.],[1.]),([1.],[1.]),([float('nan')],[2.])])
def test_invalid_windows_are_rejected_without_clipping(start,end):
    exposure, _ = functions()
    with pytest.raises(ValueError):
        exposure(np.array([[20.,35.,35.,20.]]), start, end, 30)


def test_milk_date_discrepancy_includes_both_start_and_duration():
    from research.earths_future_revision.window_prediction_figure import window_discrepancies
    values=window_discrepancies([10.,10.],[20.,20.],[13.,10.],[17.,25.])
    np.testing.assert_allclose(values['flowering'],[3.,0.])
    np.testing.assert_allclose(values['milk'],[0.,5.])
    np.testing.assert_allclose(values['duration'],[-3.,5.])
