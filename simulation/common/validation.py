"""Shared day-error definitions and model-specific held-out evaluation."""
import argparse
from pathlib import Path
import json

import numpy as np
import pandas as pd

from model.api import IowaModel, load, predict
from model.common.schema import N_STAGES
from model.common.checkpoints import fit_directory


def score_schedules(schedules, labels):
    from .metrics import stage_interval_error
    schedules = np.asarray(schedules, float)
    heads = labels.stage_index.to_numpy(int)
    observed = labels.elapsed_days.to_numpy(float)
    if schedules.shape != (len(labels), N_STAGES):
        raise ValueError('One seventeen-stage schedule per observation required')
    error = schedules[np.arange(len(labels)), heads] - observed
    assessments = labels.observation_role.eq('stage_at_visit').to_numpy()
    if assessments.any():
        error[assessments] = stage_interval_error(schedules[assessments], heads[assessments], observed[assessments])
    valid = np.isfinite(error)
    return dict(count=int(valid.sum()), unavailable=int((~valid).sum()),
        MAE_d=float(np.abs(error[valid]).mean()) if valid.any() else None,
        bias_d=float(error[valid].mean()) if valid.any() else None)


def validate(family, artifact, raw, lengths, context, units, ids, labels):
    model = artifact if isinstance(artifact, IowaModel) else IowaModel(family, artifact)
    if model.family != family:
        raise ValueError('Validation model family differs')
    ids = np.asarray(ids, int)
    selected = labels[labels.u.isin(ids)].copy()
    schedules = predict(model, raw, lengths, context, units, ids)
    positions = pd.Index(ids).get_indexer(selected.u)
    return dict(family=family, **score_schedules(schedules[positions], selected))


def main(family):
    parser = argparse.ArgumentParser(description='Validate one model on its saved independent test membership.')
    parser.add_argument('--artifact', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    from .data import load_dataset as load_data
    data = load_data(args.data)
    model = load(args.artifact, family)
    folder = fit_directory(args.artifact)
    memberships = pd.read_csv(folder / 'memberships.csv.gz')
    ids = memberships.loc[memberships.role.eq('test'), 'u'].to_numpy(int)
    result = validate(family, model, data.raw, data.lengths, data.context, data.units, ids, data.labels)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
