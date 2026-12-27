import numpy as np
import pytest
from research.earths_future_revision.story_evidence import ecdf_knots,hot_intervals


def test_ecdf_retains_zero_mass_ties_and_full_tail():
    q=ecdf_knots([0,0,1,1,400])
    np.testing.assert_array_equal(q.absolute_error_d,[0,1,400])
    np.testing.assert_allclose(q.cumulative_fraction,[.4,.8,1])
    z=ecdf_knots(np.zeros(17))
    assert z.to_dict('records')==[dict(absolute_error_d=0.,cumulative_fraction=1.)]


def test_rank_thinning_has_bounded_vertical_error():
    rng=np.random.default_rng(43)
    values=np.r_[np.zeros(201),rng.lognormal(1,2,10000)]
    q=ecdf_knots(values,max_knots=31)
    grid=np.unique(values)
    exact=np.searchsorted(np.sort(values),grid,side='right')/len(values)
    at=np.searchsorted(q.absolute_error_d,grid,side='right')-1
    approx=q.cumulative_fraction.to_numpy()[at]
    assert (exact>=approx-1e-15).all()
    assert (exact-approx).max()<=np.ceil((len(values)-1)/30)/len(values)+1e-15


def test_hot_day_overlap_uses_fractional_boundaries_and_inclusive_threshold():
    q=hot_intervals([29,30,35,28],.5,2.25)
    np.testing.assert_array_equal(q.day,[1,2])
    np.testing.assert_allclose(q.weight_d,[1,.25])
    assert q.weight_d.sum()==1.25
    assert hot_intervals([10,20],0,2).empty


@pytest.mark.parametrize('start,end',[(-.1,1),(1,1),(0,3)])
def test_hot_day_overlap_rejects_invalid_windows_instead_of_clipping(start,end):
    with pytest.raises(ValueError):hot_intervals([30,35],start,end)
