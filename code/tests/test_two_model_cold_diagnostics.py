"""Cold-response diagnostics preserve the paired two-model estimand."""
import numpy as np
import pandas as pd
import pytest


def test_paired_scores_do_not_require_another_model_for_eligibility():
    from research.earths_future_revision.two_model_cold_diagnostics import summarize
    q = pd.DataFrame(dict(location_id=['a','b'],weather_cell=['a','b'],
        temperature=[9.,9.],observed=[10.,10.],linear=[15.,20.],residual=[11.,9.]))
    result = summarize(q,replicates=0)
    assert result['records']==2
    assert result['linear_mae']==7.5
    assert result['residual_mae']==1.
    assert result['ml_gain']==6.5


def test_temperature_integral_retains_fractional_overlap_and_rejects_clipping():
    from research.earths_future_revision.two_model_cold_diagnostics import interval_mean
    prefix=np.array([[0.,10.,30.,60.]])
    assert interval_mean(prefix,[0],[.5],[2.5]).item()==20.
    assert np.isnan(interval_mean(prefix,[0],[-1.],[2.]).item())


def test_carryover_accounting_uses_calendar_year_and_reconciles_gain():
    from research.earths_future_revision.two_model_cold_diagnostics import winter_tables
    q=pd.DataFrame(dict(protocol=['spatial']*2,phase=['milk_maturity']*2,
        u=[0,1],location_id=['a','b'],weather_cell=['a','b'],year=[2020,2020],
        sowing_doy=[100,100],temperature=[12.,12.],observed=[50.,50.],
        observed_end=[150.,150.],linear=[200.,80.],residual=[50.,60.],
        linear_end=[300.,180.],residual_end=[150.,160.],
        linear_error=[150.,30.],residual_error=[0.,10.]))
    accounting,predictions,distribution=winter_tables(q,replicates=0)
    tail=accounting.query("group=='cold' and category=='linear_next_year'").iloc[0]
    assert tail.sequences==1
    assert tail.total_phase_mae_gain==85.
    assert tail.share_of_phase_mae_gain_percent==pytest.approx(150/170*100)
    assert predictions.query("group=='cold' and family=='T'").iloc[0].next_year_percent==50.
    assert predictions.query("group=='cold' and family=='linear_MLP'").iloc[0].next_year_percent==0.


def test_integrated_response_matches_an_independently_known_linear_function():
    import torch
    from research.earths_future_revision.two_model_cold_response import integrated_change
    network=torch.nn.Linear(3,1)
    with torch.no_grad():
        network.weight.copy_(torch.tensor([[2.,-3.,1.]]));network.bias.fill_(7.)
    start=np.array([[0.,1.,2.]],np.float32)
    end=np.array([[3.,2.,1.]],np.float32)
    values,error=integrated_change(network,start,end)
    np.testing.assert_allclose(values,[[6.,-3.,-1.]],atol=1e-6)
    np.testing.assert_allclose(error,0.,atol=1e-6)


def test_diagnostic_figure_has_no_figure_or_panel_titles():
    import matplotlib.pyplot as plt
    from research.earths_future_revision.two_model_cold_figures import create_figure
    pulses=pd.DataFrame([dict(protocol=p,phase='milk_maturity',group='below15C',warming_c=2.,
                             metric=m,value=v,low=v-.5,high=v+.5)
        for p in ('spatial','temporal_2011')
        for m,v in [('linear_duration_change_d',-10.),('residual_duration_change_d',-1.)]])
    alternative=pulses.assign(warming_c=1., value=5., low=4., high=6.)
    fig=create_figure(dict(temperature_pulse_summary=pd.concat([pulses, alternative])))
    try:
        assert fig._suptitle is None
        assert len(fig.axes)==1
        assert all(not ax.get_title() for ax in fig.axes)
        assert all(not ax.get_title(loc='left') and not ax.get_title(loc='right') for ax in fig.axes)
        # The figure now uses interval capsules.  Validate the centre markers
        # directly instead of depending on Matplotlib's errorbar container.
        points = [line for line in fig.axes[0].lines if line.get_marker() in {'o', 's'}]
        assert len(points) == 2
        for point, expected in zip(points, (-10., -1.), strict=True):
            np.testing.assert_allclose(point.get_ydata(), expected)
    finally:
        plt.close(fig)
