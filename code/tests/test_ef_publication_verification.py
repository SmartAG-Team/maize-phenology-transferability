"""Publication checks bind displayed figures to their numerical workbooks."""

import hashlib
import json

import pandas as pd
import pytest
from PIL import Image

from research.earths_future_revision.verification import verify_figure_bundle


def bundle(tmp_path):
    stem = 'fig1'
    Image.new('RGB', (2244, 600), 'white').save(tmp_path / f'{stem}.png', dpi=(300, 300))
    with pd.ExcelWriter(tmp_path / f'{stem}.xlsx') as writer:
        pd.DataFrame({'panel': ['(a)'], 'temperature_c': [30.0]}).to_excel(
            writer, sheet_name='plotted_data', index=False)
        pd.DataFrame({'field': ['unit'], 'value': ['C']}).to_excel(
            writer, sheet_name='metadata', index=False)
    (tmp_path / f'{stem}_caption.txt').write_text('Fig. 1. Test quantity. (a) Temperature in degrees Celsius.\n')
    digest = lambda suffix: hashlib.sha256((tmp_path / (stem + suffix)).read_bytes()).hexdigest()
    proof = dict(complete=True, width_cm=19, font_pt=12, dpi=300,
        figure_sha256=digest('.png'), plot_data_sha256=digest('.xlsx'),
        text=[dict(text='(a)', font_pt=12, bounds_fraction=[0.1, 0.1, 0.2, 0.2])])
    (tmp_path / f'{stem}_verification.json').write_text(json.dumps(proof))
    return stem


def test_changed_numerical_workbook_is_rejected(tmp_path):
    stem = bundle(tmp_path)
    assert verify_figure_bundle(tmp_path, stem)['complete']
    with pd.ExcelWriter(tmp_path / f'{stem}.xlsx') as writer:
        pd.DataFrame({'temperature_c': [35.0]}).to_excel(writer, index=False)
    with pytest.raises(ValueError, match='workbook'):
        verify_figure_bundle(tmp_path, stem)


def test_export_cannot_claim_twelve_point_text_with_smaller_annotation(tmp_path):
    stem = bundle(tmp_path)
    path = tmp_path / f'{stem}_verification.json'
    proof = json.loads(path.read_text())
    proof['text'][0]['font_pt'] = 8
    path.write_text(json.dumps(proof))
    with pytest.raises(ValueError, match='12 pt'):
        verify_figure_bundle(tmp_path, stem)
