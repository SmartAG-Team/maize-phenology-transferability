"""Render the current paper from its frozen final article and supplementary content."""

from pathlib import Path

import json

from research.iowa_beta_qc.manuscript import render_documents

if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    print(json.dumps(render_documents(source=root / 'paper', destination=root / 'outputs/paper', figures=root / 'paper/figures'), indent=2))
