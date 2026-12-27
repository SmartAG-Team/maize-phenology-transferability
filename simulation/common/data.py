"""Prepared study inputs in data/ and fitted model checkpoints in model/."""

from data_paths import dataset_file, release_directory, SIMULATION_RESULTS, WEATHER
from pathlib import Path
from types import SimpleNamespace
import json

import numpy as np
import pandas as pd
from .weather_store import open_native_inputs

from model.common.schema import MODEL_FOLDERS, VERSION
from simulation.provenance import verify_recorded_hash,sha

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data'
BASE = DATA / 'simulation_results' / VERSION
MODEL_ROOT = ROOT / 'model'
SSP_SOURCE = SIMULATION_RESULTS / 'iowa_ssp_20261030'
CLIMATE_RAW = WEATHER
RESULTS = SIMULATION_RESULTS / 'model_simulations'
DEFAULT_CASE = 'spatial_f0_w0.25'


def checkpoint_path(family, case=DEFAULT_CASE, *, model_root=MODEL_ROOT, experiment=VERSION):
    if family not in MODEL_FOLDERS:
        raise ValueError('Unsupported model family')
    for value in [case, experiment]:
        if not value or Path(value).name != value or value in ['.', '..']:
            raise ValueError('Single experiment and case directory names required')
    return Path(model_root) / MODEL_FOLDERS[family] / 'weights' / experiment / case / 'model.json'


def _load_frozen_dataset(base=BASE, verify=True):
    base = release_directory(base)
    metadata = json.loads(((dataset_file(base, 'manifest.json'))).read_text())
    if metadata.get('version') != VERSION:
        raise ValueError('Unsupported frozen dataset version')
    if verify:
        for name, digest in metadata['output_sha256'].items():
            if not verify_recorded_hash((dataset_file(base, name)), digest):
                raise ValueError('Changed prepared input: ' + name)
    with open_native_inputs(dataset_file(base, 'native_inputs.npz')) as arrays:
        values = {name: arrays[name] for name in ['raw', 'lengths', 'context']}
    frames = {name: pd.read_csv((dataset_file(base, f'{name}.csv.gz')), low_memory=False)
        for name in ['units', 'labels', 'dates', 'visits']}
    if not np.array_equal(frames['units'].u, np.arange(len(values['raw']))):
        raise ValueError('Prepared unit identifiers and weather arrays differ')
    return SimpleNamespace(**values, metadata=metadata, base=base, **frames)


def load_dataset(base=BASE, verify=True):
    data=_load_frozen_dataset(base,verify)
    if data.base==BASE.resolve():
        from .shared_data import table_paths,attach_shared_tables
        if table_paths()['manifest'].exists():
            return attach_shared_tables(data,verify=verify)
    return data


def random_split(units, fold=0, seed=17):
    if fold not in range(5):
        raise ValueError('Five-fold random validation requires fold 0 through 4')
    groups = np.array(sorted(units.random_group.unique()), dtype=object)
    np.random.default_rng(seed).shuffle(groups)
    target_groups = set(groups[np.arange(len(groups)) % 5 == fold])
    source_groups = groups[~np.isin(groups, list(target_groups))].copy()
    np.random.default_rng(seed + 100 + fold).shuffle(source_groups)
    tuning_groups = set(source_groups[:max(1, int(np.ceil(.2 * len(source_groups))))])
    target = units.u[units.random_group.isin(target_groups)].to_numpy(int)
    validation = units.u[units.random_group.isin(tuning_groups)].to_numpy(int)
    train = units.u[~units.random_group.isin(target_groups | tuning_groups)].to_numpy(int)
    return train, validation, target


# Public compatibility name for the original experiment runner.
load = load_dataset
