"""Regional model contrasts retain matched sequences and equal location weights."""
import pandas as pd
import pytest

from research.earths_future_revision import model_choice


def records():
    rows=[]
    for u,location in [(0,'A'),(1,'A'),(2,'B')]:
        for family in ['T','nonlinear_T','residual_RF','residual_MLP','thermal_transformer']:
            start=10.;duration=10.;heat=2.
            if family=='T':
                start=0. if location=='A' else 30.
                duration=5. if location=='A' else 15.
                heat=0. if location=='A' else 10.
            rows.append(dict(u=u,location_id=location,en_zone='MDS',family=family,
                start_d=start,end_d=start+duration,duration_d=duration,hot_30_d=heat))
    return pd.DataFrame(rows)


def test_unequal_sequence_counts_do_not_reweight_locations():
    tables=model_choice.summarize(records())
    mean=tables['regional_means'].set_index(['en_zone','family']).loc[('MDS','T')]
    assert mean.start_d==15.
    assert mean.duration_d==10.
    assert mean.hot_30_d==5.
    contrast=tables['regional_contrasts'].set_index(['en_zone','family']).loc[('MDS','T')]
    assert contrast.start_d==5.
    assert contrast.duration_d==0.
    assert contrast.hot_30_d==3.


def test_sequence_ranges_are_not_ranges_of_regional_means():
    spread=model_choice.summarize(records())['regional_spread'].set_index(['en_zone','ensemble','metric'])
    row=spread.loc[('MDS','all_five','start_d')]
    assert row.mean_sequence_range_d==15.
    assert row.range_of_regional_means_d==5.
    assert spread.loc[('MDS','all_five','duration_d')].mean_sequence_range_d==5.
    assert spread.loc[('MDS','without_linear','start_d')].mean_sequence_range_d==0.


def test_incomplete_or_duplicated_model_panels_are_rejected():
    data=records()
    with pytest.raises(ValueError,match='five models'):
        model_choice.summarize(data.iloc[1:])
    with pytest.raises(ValueError,match='Duplicate'):
        model_choice.summarize(pd.concat([data,data.iloc[:1]]))


def test_invalid_window_is_not_silently_averaged():
    data=records();data.loc[0,'end_d']=-1.
    with pytest.raises(ValueError,match='window'):
        model_choice.summarize(data)
