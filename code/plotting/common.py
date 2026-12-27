"""Publication figures from qualified joint-European coverage and fitted evidence.

Only observed inputs and completed experiment outputs are plotted. Each PNG has
an Excel plotting-data workbook, caption and checked export receipt.
"""

from __future__ import annotations

from data_paths import resolve_legacy_path

import hashlib

import json

from pathlib import Path

import matplotlib.pyplot as plt

from matplotlib.text import Text

import pandas as pd

from PIL import Image

from pyproj import Transformer

from observations.weather_inputs import ROOT

WIDTH, FONT, DPI = 19., 12, 300

MODELS = ['T', 'nonlinear_T', 'residual_RF', 'residual_MLP', 'thermal_transformer']

MODEL_COLORS = dict(zip(MODELS, ['#0072B2', '#E69F00', '#009E73', '#CC79A7', '#56B4E9', '#D55E00']))

ZONE_COLORS = ['#443983', '#31688E', '#21918C', '#35B779', '#FDE725']

DWD_BBCH = [10, 31, 53, 61, 75, 83, 87]

CATEGORIES = ['09', '10–30', '31–52', '53–60', '61–74', '75–82', '83–86', '87+']

STYLE = {'font.family': 'DejaVu Sans', 'font.size': FONT, 'axes.labelsize': FONT,
    'xtick.labelsize': FONT, 'ytick.labelsize': FONT, 'legend.fontsize': FONT}

BASEMAP = ROOT / 'code/plotting/assets/naturalearth/ne_50m_admin_0_countries.shp'

TO_MAP = Transformer.from_crs(4326, 3035, always_xy=True)

def sha(path):
    return hashlib.sha256(resolve_legacy_path(path).read_bytes()).hexdigest()

def _metadata(values):
    return pd.DataFrame([(key, json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value)
        for key, value in values.items()], columns=['field', 'value'])

def _axis(fig, x, y, width, height, figure_height, panel):
    ax = fig.add_axes([x / WIDTH, y / figure_height, width / WIDTH, height / figure_height])
    ax._publication_panel = f'({panel})' if panel is not None else None
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_edgecolor('#6E7B83')
        spine.set_linewidth(.7)
    if panel is not None:
        ax.text(0, 1.035, f'({panel})', transform=ax.transAxes, ha='left', va='bottom', fontsize=FONT)
    return ax

def _finish(base, stem, fig, tables, caption, *, extra=None, inputs=()):
    destination = Path(base) / 'figures'
    destination.mkdir(exist_ok=True)
    figure_height = fig.get_figheight() * 2.54
    if figure_height > 21.5 + 1e-8:
        raise AssertionError((stem, 'native figure leaves insufficient A4 caption space', figure_height))
    inputs = list(inputs)
    if any(Path(path).name in ['overall.csv', 'stages.csv', 'zones.csv', 'countries.csv', 'structural_contrasts.csv'] for path in inputs):
        summary = Path(base) / 'analysis/summary.json'
        if summary.exists():
            inputs.append(summary)
    fig.canvas.draw()
    axis_scales = [dict(panel=getattr(ax, '_publication_panel', None),
        xlabel=ax.get_xlabel(), ylabel=ax.get_ylabel(),
        x_limits=[float(value) for value in ax.get_xlim()], y_limits=[float(value) for value in ax.get_ylim()],
        x_ticks=[float(value) for value in ax.get_xticks()], y_ticks=[float(value) for value in ax.get_yticks()])
        for ax in fig.axes]
    metadata = dict(width_cm=WIDTH, height_cm=figure_height, font_pt=FONT, dpi=DPI,
        png_only=True, stage_categories=(extra or {}).get('stage_labels', CATEGORIES), DWD_BBCH=DWD_BBCH,
        model_colors=MODEL_COLORS, zone_colors=ZONE_COLORS,
        axis_scales=axis_scales,
        source_files={str(path): sha(path) for path in inputs if Path(path).exists()},
        caption_words=len(caption.split()), **(extra or {}))
    with pd.ExcelWriter(destination / f'{stem}.xlsx', engine='openpyxl') as writer:
        for name, frame in tables:
            frame.to_excel(writer, sheet_name=name[:31], index=False)
        _metadata(metadata).to_excel(writer, sheet_name='metadata', index=False)
    renderer = fig.canvas.get_renderer()
    texts = []
    artists = []
    for artist in fig.findobj(Text):
        if not artist.get_visible() or not artist.get_text():
            continue
        bounds = artist.get_window_extent(renderer).transformed(fig.transFigure.inverted())
        if abs(artist.get_fontsize() - FONT) > 1e-8:
            raise AssertionError((stem, 'font size', artist.get_text(), artist.get_fontsize()))
        if not (bounds.x0 >= -.001 and bounds.y0 >= -.001 and bounds.x1 <= 1.001 and bounds.y1 <= 1.001):
            raise AssertionError((stem, 'text outside canvas', artist.get_text(), bounds))
        texts.append(dict(text=artist.get_text(), font_pt=FONT, bounds_fraction=list(bounds.bounds)))
        artists.append((artist.get_text(), bounds))
    for label, bounds in artists:
        if len(label) == 3 and label.startswith('(') and label.endswith(')'):
            for other_label, other_bounds in artists:
                if other_label != label and bounds.overlaps(other_bounds):
                    raise AssertionError((stem, 'panel label overlaps text', label, other_label))
    path = destination / f'{stem}.png'
    fig.savefig(path, dpi=DPI, facecolor='white')
    fig.savefig(f'/tmp/joint_europe_{stem}_preview.png', dpi=120, facecolor='white')
    plt.close(fig)
    with Image.open(path) as im:
        assert im.format == 'PNG' and abs(im.width / DPI * 2.54 - WIDTH) < .02
        assert all(abs(value - DPI) < .1 for value in im.info['dpi'])
        metadata['pixels'] = list(im.size)
    assert not path.with_suffix('.pdf').exists() and not path.with_suffix('.svg').exists()
    metadata.update(complete=True, all_text_within_canvas=True, text=texts,
        figure_sha256=sha(path), plot_data_sha256=sha(destination / f'{stem}.xlsx'))
    (destination / f'{stem}_caption.txt').write_text(caption + '\n')
    (destination / f'{stem}_verification.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + '\n')
    return dict(figure=stem, status='complete', png=str(path))
