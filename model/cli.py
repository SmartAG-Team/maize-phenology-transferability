"""Predict all seventeen stage dates with a retained fitted model."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from .api import load, predict
from .common.schema import FAMILIES, STAGES
from .common.checkpoints import fit_directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifact', type=Path, required=True)
    parser.add_argument('--family', choices=FAMILIES)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--all-units', action='store_true')
    args = parser.parse_args()
    model = load(args.artifact, args.family)
    from research.iowa_beta_qc.data import load as load_data
    data = load_data(args.data)
    folder = fit_directory(args.artifact)
    if args.all_units:
        ids = data.units.u.to_numpy(int)
    else:
        membership = pd.read_csv(folder / 'memberships.csv.gz')
        ids = membership.loc[membership.role.eq('test'), 'u'].to_numpy(int)
    schedules = predict(model, data.raw, data.lengths, data.context, data.units, ids)
    columns=['unit','source','sowing_date']
    if 'site_id' in data.units:columns.insert(1,'site_id')
    result = data.units.set_index('u').loc[ids, columns].reset_index()
    for head, stage in enumerate(STAGES):
        result[stage + '_days_after_sowing'] = schedules[:, head]
        result[stage + '_date'] = (pd.to_datetime(result.sowing_date) + pd.to_timedelta(schedules[:, head], unit='D')).dt.strftime('%Y-%m-%d')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
