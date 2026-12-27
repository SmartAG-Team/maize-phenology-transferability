"""Dataset-level calibration, test evaluation and historical simulation drivers."""

from data_paths import dataset_file, resolve_legacy_path
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import pickle

import numpy as np
import pandas as pd

from model.api import load, predict
from model.common.artifacts import sha
from model.common.checkpoints import fit_directory
from model.common.schema import MODEL_FOLDERS, STAGES, VERSION
from .data import BASE, DATA, DEFAULT_CASE, MODEL_ROOT, RESULTS, checkpoint_path, load_dataset
from .io import serializable
from .validation import validate


def output_directory(family, workflow, experiment, *, case=None, output=None):
    checkpoint_path(family, case or DEFAULT_CASE, experiment=experiment)
    folder = Path(output) if output is not None else RESULTS / experiment / MODEL_FOLDERS[family] / workflow
    if case is not None and output is None:
        folder = folder / case
    folder = resolve_legacy_path(folder)
    # Immutable input releases, code, and fitted weights are never workflow outputs.
    if folder.is_relative_to(DATA.resolve()) and not folder.is_relative_to(RESULTS.resolve()):
        raise ValueError('Workflow output overlaps source data')
    for source in ['model', 'simulation', 'code', 'paper', 'data/other/provenance']:
        root = DATA.parent / source
        if folder.is_relative_to(root.resolve()):
            raise ValueError('Workflow output overlaps preserved source or model files')
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def write_json(path, value):
    Path(path).write_text(json.dumps(serializable(value), indent=2, allow_nan=False) + '\n')


def require_new(*paths):
    existing = [str(path) for path in paths if Path(path).exists()]
    if existing:
        raise FileExistsError('Choose a new output; existing workflow files: ' + ', '.join(existing))


def shared_input_provenance(dataset):
    if not hasattr(dataset,'shared_manifest'):
        return {}
    return dict(shared_tables_sha256={key:value['sha256'] for key,value in
        dataset.shared_manifest['files'].items()},site_key='site_id',weather_key=['site_id','date'])


def read_model(family, case=DEFAULT_CASE, *, experiment=VERSION, model_root=MODEL_ROOT, artifact=None):
    path = Path(artifact) if artifact is not None else checkpoint_path(family, case,
        experiment=experiment, model_root=model_root)
    path = resolve_legacy_path(path)
    return load(path, family), path


def test_ids(data, artifact, limit=None):
    folder = fit_directory(artifact)
    index = json.loads(Path(artifact).read_text()) if Path(artifact).suffix == '.json' else {}
    source = index.get('source', {})
    complete_path = folder / 'complete.json'
    complete = json.loads(complete_path.read_text())
    expected = source.get('dataset_manifest_sha256', complete['signature']['dataset_manifest_sha256'])
    if expected != sha((dataset_file(data.base, 'manifest.json'))):
        raise ValueError('Checkpoint and prepared dataset manifests differ')
    if source.get('complete_sha256') is not None and source['complete_sha256'] != sha(complete_path):
        raise ValueError('Saved split provenance changed')
    membership_path = folder / 'memberships.csv.gz'
    if sha(membership_path) != complete['files']['memberships.csv.gz']:
        raise ValueError('Saved test membership changed')
    membership = pd.read_csv(membership_path, low_memory=False)
    selected = membership.loc[membership.role.eq('test')]
    indexed = data.units.set_index('u')
    if not selected.u.isin(indexed.index).all() or not np.array_equal(
            selected.unit.to_numpy(), indexed.loc[selected.u, 'unit'].to_numpy()):
        raise ValueError('Saved test membership and prepared unit identities differ')
    ids = selected.u.to_numpy(int)
    if limit is not None:
        if limit <= 0:
            raise ValueError('Positive sample limit required')
        ids = ids[:limit]
    return ids


def simulate(family, raw, lengths, context, units, *, case=DEFAULT_CASE, experiment=VERSION,
             model_root=MODEL_ROOT, artifact=None, ids=None):
    model, _ = read_model(family, case, experiment=experiment, model_root=model_root, artifact=artifact)
    return predict(model, raw, lengths, context, units, ids)


def historical(family, *, case=DEFAULT_CASE, data=BASE, experiment=VERSION, model_root=MODEL_ROOT,
               artifact=None, output=None, limit=None):
    dataset = load_dataset(data)
    model, index = read_model(family, case, experiment=experiment, model_root=model_root, artifact=artifact)
    case = fit_directory(index).name
    ids = test_ids(dataset, index, limit)
    folder = output_directory(family, 'historical', experiment, case=case, output=output)
    schedules, table, receipt = (folder / name for name in ['stage_dates.npz', 'stage_dates.csv.gz', 'receipt.json'])
    require_new(schedules, table, receipt)
    dates = predict(model, dataset.raw, dataset.lengths, dataset.context, dataset.units, ids)
    np.savez_compressed(schedules, u=ids, stage_order=np.asarray(STAGES), dates=dates)
    columns=['u','unit','site','year','sowing_date']
    if 'site_id' in dataset.units:columns.insert(2,'site_id')
    frame = dataset.units.iloc[ids][columns].copy()
    for head, stage in enumerate(STAGES):
        frame[stage + '_days_after_sowing'] = dates[:, head]
    frame.to_csv(table, index=False, compression={'method': 'gzip', 'mtime': 0})
    result = dict(complete=True, family=family, workflow='historical', case=case, units=len(ids),
        sampled=limit is not None, membership='saved independent test units',
        model_index=str(index), model_index_sha256=sha(index),
        dataset_manifest_sha256=sha((dataset_file(dataset.base, 'manifest.json'))),
        stage_order=list(STAGES), date_unit='days_after_sowing',
        files={p.name: sha(p) for p in [schedules, table]},**shared_input_provenance(dataset))
    write_json(receipt, result)
    return result


def validation(family, *, case=DEFAULT_CASE, data=BASE, experiment=VERSION, model_root=MODEL_ROOT,
               artifact=None, output=None, limit=None):
    dataset = load_dataset(data)
    model, index = read_model(family, case, experiment=experiment, model_root=model_root, artifact=artifact)
    case = fit_directory(index).name
    ids = test_ids(dataset, index, limit)
    # A .json output retains the original model-wise validation CLI contract.
    json_output = output is not None and Path(output).suffix == '.json'
    folder = output_directory(family, 'validation', experiment, case=case,
        output=Path(output).parent if json_output else output)
    target = folder / Path(output).name if json_output else folder / 'metrics.json'
    require_new(target)
    result = validate(family, model, dataset.raw, dataset.lengths, dataset.context, dataset.units, ids, dataset.labels)
    result.update(complete=True, workflow='validation', case=case, test_units=len(ids), sampled=limit is not None,
        model_index=str(index), model_index_sha256=sha(index),
        dataset_manifest_sha256=sha((dataset_file(dataset.base, 'manifest.json'))),
        error_definition='simulated minus observed; zero inside a predicted stage interval', unit='d',
        **shared_input_provenance(dataset))
    write_json(target, result)
    return result


def calibration(family, *, experiment, case=DEFAULT_CASE, data=BASE, model_root=MODEL_ROOT,
                output=None, steps=320):
    from simulation.calibration import fit_bundle
    from simulation.checkpoints import export_checkpoint
    from simulation.runner import design, split, fit_signature
    cases = {item.name: item for item in design()}
    if case not in cases:
        raise ValueError('Choose one of the eleven published sampling cases')
    # Export never overwrites the existing paper weights.
    destination = checkpoint_path(family, case, experiment=experiment, model_root=model_root)
    if destination.exists():
        raise FileExistsError('Choose a new calibration experiment: ' + str(destination))
    dataset = load_dataset(data)
    declared = cases[case]
    train, tuning, test, excluded = split(dataset.units, declared)
    lengths = dataset.lengths.copy()
    if declared.protocol == 'temporal':
        prefix = (pd.Timestamp(f'{declared.cutoff}-01-01') - pd.to_datetime(dataset.units.sowing_date)).dt.days.to_numpy()
        source = np.r_[train, tuning]
        lengths[source] = np.minimum(lengths[source], np.maximum(prefix[source], 0))
    root = output_directory(family, 'calibration', experiment, output=output)
    folder = root / case
    folder.mkdir(parents=True, exist_ok=True)
    bundle_path, membership_path, complete_path = (folder / name for name in
        ['bundle.pkl', 'memberships.csv.gz', 'complete.json'])
    require_new(bundle_path, membership_path, complete_path)
    bundle = fit_bundle(dataset.raw, lengths, dataset.context, dataset.units, dataset.dates, dataset.visits,
        train, tuning, steps=steps, joint_weight=declared.joint_weight, seed=17 + declared.fold, family=family)
    with bundle_path.open('wb') as stream:
        pickle.dump(bundle, stream, protocol=pickle.HIGHEST_PROTOCOL)
    membership = pd.concat([dataset.units.iloc[ids].assign(role=role)
        for ids, role in [(train, 'training'), (tuning, 'validation'), (test, 'test'), (excluded, 'excluded')]])
    membership.to_csv(membership_path, index=False, compression={'method': 'gzip', 'mtime': 0})
    receipt = folder / 'fit_receipt.json'
    write_json(receipt, bundle['receipts'])
    signature = fit_signature(dataset.base, declared, steps)
    signature['family'] = family
    result = dict(complete=True, family=family, case=asdict(declared), signature=signature,
        train_units=len(train), validation_units=len(tuning), test_units=len(test), excluded_units=len(excluded),
        temporal_weather_prefixes_enforced=declared.protocol == 'temporal',
        stage_order=list(STAGES), files={p.name: sha(p) for p in [bundle_path, membership_path, receipt]})
    write_json(complete_path, result)
    index = export_checkpoint(bundle_path, model_root=model_root, experiment=experiment)
    return dict(result, model_index=str(index))


def parser(family, workflow):
    command = argparse.ArgumentParser(description=f'{workflow} for {MODEL_FOLDERS[family]}')
    command.add_argument('--data', type=Path, default=BASE, help='Prepared dataset release under data/simulation_results')
    command.add_argument('--case', default=DEFAULT_CASE)
    command.add_argument('--experiment', required=workflow == 'calibration', **({} if workflow == 'calibration' else {'default': VERSION}))
    command.add_argument('--model-root', type=Path, default=MODEL_ROOT)
    command.add_argument('--output', type=Path)
    if workflow == 'calibration':
        command.add_argument('--steps', type=int, default=320)
    else:
        command.add_argument('--artifact', type=Path, help='Override the model-specific checkpoint index')
        command.add_argument('--limit', type=int, help='Evaluate a small test-unit sample; reports are labelled sampled')
    return command


def main(family, workflow):
    args = vars(parser(family, workflow).parse_args())
    result = {'calibration': calibration, 'validation': validation, 'historical': historical}[workflow](family, **args)
    print(json.dumps(serializable(result), allow_nan=False))
