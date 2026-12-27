"""Renumbered main-text equations retain the correct editable expression."""

from docx import Document

from research.iowa_beta_qc.manuscript import editable_equation

def test_exposure_equation_can_be_numbered_three():
    document=Document()
    editable_equation(document,'3',definition=False,equation_kind='weather_exposure')
    xml=document._element.xml
    assert 'ω' in xml and 'Tmax' in xml and 'τ' in xml
    assert 'δ' not in xml and '𝒵' not in xml
    assert '(3)' in ''.join(document._element.itertext())

def test_weights_keep_their_expression_after_blend_equation_is_removed():
    document=Document()
    editable_equation(document,'S6',source_number='S7',definition=False)
    xml=document._element.xml
    assert 'K' in xml and 'Y' in xml and 'ρ' not in xml
    assert '(S6)' in ''.join(document._element.itertext())
