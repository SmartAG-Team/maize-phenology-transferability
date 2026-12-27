"""Small negative confidence bounds must retain their sign after rounding."""

import pytest

from research.iowa_beta_qc.focused_story import format_signed

@pytest.mark.parametrize('value,digits,expected',[
 (-.00111,3,'-0.001'),(-.00873,3,'-0.009'),(-.00001,3,'0.000'),(-.00001,2,'0.00')])
def test_signed_limits_preserve_nonzero_negative_values(value,digits,expected):
 assert format_signed(value,digits)==expected
