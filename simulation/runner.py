"""Restartable full-cohort random, spatial and temporal five-model experiments."""

from data_paths import release_directory

from data_paths import dataset_file
from pathlib import Path
import argparse
from dataclasses import dataclass, asdict
import gc
import hashlib
import json
import pickle
import time

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from . import STAGES, VERSION, BETA_CURVATURE_GRID, BETA_SOURCE_DOI
from .common.data import BASE, ROOT, load, random_split, sha
from . import calibration as learning
from .common.io import serializable
from .provenance import verify_existing_case
from .checkpoints import export_bundle


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(serializable(value), ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


@dataclass(frozen=True)
class Case:
    protocol: str
    fold: int = 0
    joint_weight: float = .25
    cutoff: int = 0

    @property
    def name(self):
        return f'{self.protocol}_f{self.fold}_w{self.joint_weight:g}' + (f'_before{self.cutoff}' if self.cutoff else '')


def archived_design():
    return [Case(protocol, fold, .25) for protocol in ['random', 'spatial']
        for fold in range(5)] + [Case('temporal', 0, .25, cutoff) for cutoff in [2011, 2016]]


def design():
    return [case for case in archived_design() if case.protocol != 'temporal' or case.cutoff == 2011]


def experiment_design(base, default=None):
    """Current design by default; original extra fits only for declared archives."""
    current = design() if default is None else default()
    path = release_directory(base) / 'experiment_design.json'
    if path.exists():
        declared = json.loads(path.read_text())
        if len(declared.get('families', [])) > len(learning.FAMILIES):
            return archived_design()
    return current


def split(units, case, seed=17):
    # Preserve every original fold and inner-selection assignment by stable
    # sequence identifier, avoiding a new random allocation after exclusions.
    if 'original_u' in units:
        parent = BASE / 'fits' / case.name / 'memberships.csv.gz'
        membership = pd.read_csv(parent, usecols=['unit', 'role']).set_index('unit').role
        roles = units.unit.map(membership)
        if roles.isna().any(): raise ValueError('Cleaned sequence absent from original split')
        index = units.set_index('u')
        selections = [units.u[roles.eq(role)].to_numpy(int) for role in ['training', 'validation', 'test', 'excluded']]
        for left,right in [(selections[0],selections[1]),(selections[0],selections[2]),(selections[1],selections[2])]:
            assert not set(index.loc[left,'random_group']) & set(index.loc[right,'random_group'])
        return tuple(selections)
    if case.protocol == 'random':
        train, validation, test = random_split(units, case.fold, seed)
        excluded = np.empty(0, int)
    else:
        if case.protocol == 'spatial':
            blocks = np.array(sorted(units.spatial_block.unique()), dtype=object)
            np.random.default_rng(seed).shuffle(blocks)
            target_blocks = set(blocks[np.arange(len(blocks)) % 5 == case.fold])
            target = units.spatial_block.isin(target_blocks)
            target_cells = units.loc[target, ['weather_cell', 'x_m', 'y_m']].drop_duplicates('weather_cell')
            source_cells = units.loc[~target, ['weather_cell', 'x_m', 'y_m']].drop_duplicates('weather_cell')
            distance = cKDTree(target_cells[['x_m', 'y_m']]).query(source_cells[['x_m', 'y_m']], k=1)[0]
            safe = set(source_cells.loc[distance >= 25000 - 1e-7, 'weather_cell'])
            source = ~target & units.weather_cell.isin(safe)
        elif case.protocol == 'temporal':
            target = units.year.ge(case.cutoff)
            source = units.year.lt(case.cutoff)
        else:
            raise ValueError('Unknown validation protocol')
        source &= ~units.random_group.isin(set(units.loc[target, 'random_group']))
        groups = np.array(sorted(units.loc[source, 'random_group'].unique()), dtype=object)
        np.random.default_rng(seed + 100 + case.fold + case.cutoff).shuffle(groups)
        tuning = set(groups[:max(1, int(np.ceil(.2 * len(groups))))])
        train = units.u[source & ~units.random_group.isin(tuning)].to_numpy(int)
        validation = units.u[source & units.random_group.isin(tuning)].to_numpy(int)
        test = units.u[target].to_numpy(int)
        excluded = units.u[~source & ~target].to_numpy(int)
    index = units.set_index('u')
    for left, right in [(train, validation), (train, test), (validation, test)]:
        assert not set(index.loc[left, 'random_group']) & set(index.loc[right, 'random_group'])
    if case.protocol == 'spatial':
        assert not set(index.loc[np.r_[train, validation], 'weather_cell']) & set(index.loc[test, 'weather_cell'])
    return train, validation, test, excluded


def fit_signature(base, case, steps):
    files = sorted(p for folder in ['model', 'simulation'] for p in (ROOT / folder).rglob('*.py')
        if 'tests' not in p.parts and '__pycache__' not in p.parts)
    files.append(ROOT / 'model/common/reference_parameters.json')
    files.append(ROOT / 'data_paths.py')
    files += [ROOT / 'code/research/iowa_beta_qc' / name for name in ['data.py', 'calendar_qc.py']]
    result = dict(version=VERSION, case=asdict(case), max_updates=int(steps), device=learning._device(),
        dataset_manifest_sha256=sha((dataset_file(release_directory(base), 'manifest.json'))),
        code_sha256={str(path.relative_to(ROOT)): sha(path) for path in files},
        reference_parameters_sha256=sha(ROOT / 'model/common/reference_parameters.json'),
        thermal_response='beta', beta_curvature_grid=list(BETA_CURVATURE_GRID), beta_source_doi=BETA_SOURCE_DOI)
    if release_directory(base)==BASE:
        from .common.shared_data import table_paths
        path=table_paths()['manifest']
        if path.exists():result['shared_data_manifest_sha256']=sha(path)
    return result


def run_case(data, case, steps=320):
    if data.metadata.get('version') != VERSION:
        raise ValueError('Unsupported beta dataset version')
    if Path(data.base).resolve() == (ROOT / 'data/simulation_results/iowa_nonlinear_20261029').resolve():
        raise ValueError('Previous frozen release cannot be a beta output destination')
    start = time.monotonic()
    folder = data.base / 'fits' / case.name
    folder.mkdir(parents=True, exist_ok=True)
    signature = fit_signature(data.base, case, steps)
    complete = folder / 'complete.json'
    if complete.exists():
        record = verify_existing_case(folder, dataset_manifest=(dataset_file(data.base, 'manifest.json')))
        assert record['signature']['case'] == asdict(case)
        assert record['signature']['max_updates'] == steps
        export_bundle(folder / 'bundle.pkl', experiment=data.base.name)
        print(json.dumps(dict(case=case.name, status='verified_completed_fit')), flush=True)
        return record
    train, validation, target, excluded = split(data.units, case)
    membership = data.units[['u', 'unit', 'source', 'site', 'site_year', 'random_group', 'weather_cell',
        'spatial_block', 'year', 'zone', 'country']].copy()
    membership['role'] = 'excluded'
    for name, ids in [('training', train), ('validation', validation), ('test', target)]:
        membership.loc[membership.u.isin(ids), 'role'] = name
    membership.to_csv(folder / 'memberships.csv.gz', index=False, compression={'method': 'gzip', 'mtime': 0})
    fitting_lengths = data.lengths.copy()
    if case.protocol == 'temporal':
        prefix = (pd.Timestamp(f'{case.cutoff}-01-01') - pd.to_datetime(data.units.sowing_date)).dt.days.to_numpy()
        source = np.r_[train, validation]
        fitting_lengths[source] = np.minimum(fitting_lengths[source], np.maximum(prefix[source], 0))
        assert np.all(pd.to_datetime(data.units.loc[source, 'sowing_date']) +
            pd.to_timedelta(fitting_lengths[source] - 1, unit='D') < pd.Timestamp(f'{case.cutoff}-01-01'))
    fitting_signature = folder / 'fit_receipt.json'
    bundle_file = folder / 'bundle.pkl'
    if fitting_signature.exists():
        receipt = json.loads(fitting_signature.read_text())
        assert receipt['signature'] == signature and receipt['bundle_sha256'] == sha(bundle_file)
        with bundle_file.open('rb') as stream:
            bundle = pickle.load(stream)
    else:
        bundle = learning.fit_bundle(data.raw, fitting_lengths, data.context, data.units, data.dates, data.visits,
            train, validation, joint_weight=case.joint_weight, seed=17 + case.fold, steps=steps)
        with bundle_file.open('wb') as stream:
            pickle.dump(bundle, stream, protocol=pickle.HIGHEST_PROTOCOL)
        dump(fitting_signature, dict(complete=True, signature=signature, bundle_sha256=sha(bundle_file), fitting=bundle['receipts']))
    from model.api import save_family_indexes
    save_family_indexes(bundle_file)
    prediction = learning.predict_bundle(bundle, data.raw, data.lengths, data.context, data.units, target)
    rows = data.labels[data.labels.u.isin(target)].copy()
    lookup = {int(value): index for index, value in enumerate(target)}
    at = rows.u.map(lookup).to_numpy(int)
    heads = rows.stage_index.to_numpy(int)
    days = rows.elapsed_days.to_numpy(float)
    exported = rows[['label_id', 'unit', 'u', 'source', 'site', 'site_year', 'weather_cell', 'spatial_block',
        'year', 'country', 'zone', 'stage', 'stage_index', 'observation_role', 'elapsed_days',
        'conversion_flag', 'monotonic_adjusted', 'statistic']].copy()
    exported['case'], exported['protocol'], exported['joint_weight'] = case.name, case.protocol, case.joint_weight
    exported['fold'], exported['cutoff'] = case.fold, case.cutoff
    schedule_file = folder / 'stage_schedules.npz'
    np.savez_compressed(schedule_file, u=target, stage_order=np.array(STAGES), **prediction)
    for family in learning.FAMILIES:
        schedule = prediction[family][at]
        safe = np.where(np.isfinite(schedule), schedule, np.inf)
        stage = (days[:, None] >= safe).sum(1) - 1
        exported[family + '_date'] = schedule[np.arange(len(rows)), heads]
        exported[family + '_stage'] = stage
        probability = learning.stage_probabilities(bundle, family, schedule, days, rows.statistic.to_numpy())
        exported[family + '_nll'] = -np.log(probability[np.arange(len(rows)), heads + 1].clip(1e-10))
    exported.to_csv(folder / 'predictions.csv.gz', index=False, compression={'method': 'gzip', 'mtime': 0})
    replay_ids = np.unique(np.r_[target[:2], target[-2:],
        data.units.loc[data.units.u.isin(target) & data.units.source.eq('C2D2'), 'u'].head(2).to_numpy(int)])
    with bundle_file.open('rb') as stream:
        saved_bundle = pickle.load(stream)
    replayed = learning.predict_bundle(saved_bundle, data.raw, data.lengths, data.context, data.units, replay_ids)
    for family in learning.FAMILIES:
        np.testing.assert_allclose(replayed[family], prediction[family][[lookup[int(u)] for u in replay_ids]],
            rtol=0, atol=.02 if family == 'thermal_transformer' else .0002, equal_nan=True)
    record = dict(complete=True, case=asdict(case), signature=signature, train_units=len(train),
        validation_units=len(validation), test_units=len(target), excluded_units=len(excluded), test_observations=len(rows),
        stage_order=list(STAGES), original_trial_and_location_year_groups_disjoint=True,
        fitting_max_weather_date=(f'{case.cutoff - 1}-12-31' if case.protocol == 'temporal' else 'All supplied source years'),
        temporal_weather_prefixes_enforced=case.protocol == 'temporal',
        saved_model_replay_units=replay_ids.tolist(), saved_model_replay_passed=True,
        files={str(path.relative_to(folder)): sha(path) for path in sorted(folder.rglob('*'))
            if path.is_file() and path.name != 'complete.json'},
        seconds=time.monotonic() - start)
    dump(complete, record)
    export_bundle(bundle_file, experiment=data.base.name)
    print(json.dumps(dict(case=case.name, status='complete', seconds=record['seconds'],
        train=len(train), validation=len(validation), test=len(target), observations=len(rows))), flush=True)
    gc.collect()
    return record


def run(base=BASE, names=None, steps=320):
    base = release_directory(base)
    data = load(base)
    cases = design()
    declared = dict(version=VERSION, cases=[dict(name=case.name, **asdict(case)) for case in cases],
        primary_protocol='Five-fold random assignment of whole location-year/trial connected groups',
        spatial_protocol='Five-fold 50-km blocks with 25-km source buffer',
        temporal_protocol='Fit source planting years and observed events/weather strictly before 2011',
        validation='Independently randomized complete source groups, 20% of source groups',
        stages=list(STAGES), families=list(learning.FAMILIES), initial_steps=steps,
        source_validation_budget_extensions=[640, 1280, 2560],
        thermal_response='beta', beta_curvature_grid=list(BETA_CURVATURE_GRID), beta_source_doi=BETA_SOURCE_DOI,
        threshold_calibration='Joint mixed-loss Adam; DWD medians initialize only',
        thermal_transformer_rate='linear triangular', residual_baseline='calibrated beta nonlinear_T')
    path = release_directory(base) / 'experiment_design.json'
    if path.exists():
        previous = json.loads(path.read_text())
        assert previous['version'] == VERSION and previous['stages'] == list(STAGES)
        assert all(family in previous['families'] for family in learning.FAMILIES)
    else:
        dump(path, declared)
    if names:
        wanted = set(names)
        cases = [case for case in cases if case.name in wanted]
        assert {case.name for case in cases} == wanted
    for case in cases:
        run_case(data, case, steps)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=BASE)
    parser.add_argument('--case', nargs='+')
    parser.add_argument('--steps', type=int, default=320)
    args = parser.parse_args()
    run(args.output, args.case, args.steps)
