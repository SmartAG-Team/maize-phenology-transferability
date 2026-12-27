"""Restart and temporal-cutoff contracts for the isolated trial."""
import json
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest


def test_temporal_fitting_prefix_ends_before_cutoff_and_leaves_test_weather_intact():
    from research.earths_future_revision.linear_mlp_trial import fitting_lengths
    from simulation.runner import Case
    d=SimpleNamespace(lengths=np.array([367,367,367]),units=pd.DataFrame(dict(
        sowing_date=['2010-12-20','2010-04-01','2011-04-01'])))
    result=fitting_lengths(d,Case('temporal',cutoff=2011),np.array([0]),np.array([1]))
    assert result.tolist()==[12,275,367]
    assert d.lengths.tolist()==[367,367,367]


def test_resume_rejects_changed_signature_and_corrupt_artifact(tmp_path):
    from research.earths_future_revision.linear_mlp_trial import verify_complete
    from research.earths_future_revision.verification import sha
    f=tmp_path/'bundle.pkl';f.write_bytes(b'fit')
    record=dict(complete=True,signature={'steps':320},files={'bundle.pkl':sha(f)})
    (tmp_path/'complete.json').write_text(json.dumps(record))
    assert verify_complete(tmp_path,{'steps':320})['complete']
    with pytest.raises(ValueError,match='signature'):
        verify_complete(tmp_path,{'steps':640})
    f.write_bytes(b'changed')
    with pytest.raises(ValueError,match='artifact'):
        verify_complete(tmp_path,{'steps':320})
