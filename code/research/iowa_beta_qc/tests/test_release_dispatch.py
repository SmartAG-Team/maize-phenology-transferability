"""The current public interface exposes the same canonical implementation."""

from model import api, iowa

def test_current_interface_uses_canonical_loading_and_prediction():
    assert iowa.load is api.load
    assert iowa.predict is api.predict
