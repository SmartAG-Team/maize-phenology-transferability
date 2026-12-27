"""Export each fitted model's actual weights into its implementation folder."""

from data_paths import release_directory, resolve_legacy_path

from data_paths import dataset_file
import argparse
import json
import os
from pathlib import Path
import pickle

import numpy as np

from model.api import _validate_bundle
from model.common.artifacts import sha
from model.common.checkpoints import FORMAT, load_index, validate
from model.common.schema import FAMILIES, MODEL_FOLDERS, STAGES, VERSION
from model.common.thermal_parameters import FORMAT as THERMAL_PARAMETERS_FORMAT
from .common.io import serializable

ROOT = Path(__file__).resolve().parents[1]


def _json(path, value):
    data = (json.dumps(serializable(value), indent=2, allow_nan=False) + '\n').encode()
    if path.exists() and path.read_bytes() == data:
        return
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_bytes(data)
    temporary.replace(path)


def _catalogue(folder, family):
    cases = {}
    for path in sorted(folder.glob('*/model.json')):
        index = json.loads(path.read_text())
        if index.get('format') != FORMAT or index.get('family') != family:
            raise ValueError('Model weights catalogue contains a different family')
        cases[path.parent.name] = dict(model=str(path.relative_to(folder)),
            weights_sha256=index['weights_sha256'], validation=index['source'].get('case', {}))
    _json(folder / 'index.json', dict(format=FORMAT, model_version=VERSION,
        family=family, stage_order=list(STAGES), cases=cases))


def _thermal_parameters(model_root, family, experiment, case, index_path):
    if family not in ['T', 'nonlinear_T']:
        return
    model_dir = model_root / MODEL_FOLDERS[family]
    path = model_dir / 'parameters.json'
    if path.exists():
        data = json.loads(path.read_text())
        if (data.get('format') != THERMAL_PARAMETERS_FORMAT or data.get('family') != family
                or data.get('model_version') != VERSION or data.get('stage_order') != list(STAGES)):
            raise ValueError('Existing thermal parameter file differs: ' + str(path))
    else:
        data = dict(format=THERMAL_PARAMETERS_FORMAT, model_version=VERSION, family=family,
            stage_order=list(STAGES), threshold_unit='equivalent_degree_days', experiments={})
    _, checkpoint = load_index(index_path, family)
    index = json.loads(index_path.read_text())
    artifact = checkpoint['models'][family]
    thresholds = np.asarray(artifact['thresholds'])
    parameters = dict(artifact)
    parameters['thresholds'] = dict(zip(STAGES, thresholds.tolist()))
    record = dict(parameters=parameters, threshold_dtype=thresholds.dtype.name,
        checkpoint=str(index_path.relative_to(model_dir)), checkpoint_sha256=sha(index_path),
        source_bundle_sha256=index['source']['bundle_sha256'],
        calibration=index['calibration'], validation=index['source']['case'])
    data['experiments'].setdefault(experiment, {})[case] = record
    _json(path, data)


def _export(bundle_path, *, model_root=None, experiment=None, single=False):
    bundle_path = resolve_legacy_path(bundle_path)
    model_root = Path(model_root).resolve() if model_root is not None else ROOT / 'model'
    experiment = experiment or bundle_path.parent.parent.parent.name
    if not experiment or Path(experiment).name != experiment or experiment in ['.', '..']:
        raise ValueError('One experiment directory name required')
    with bundle_path.open('rb') as stream:
        bundle = pickle.load(stream)
    _validate_bundle(bundle)
    if single:
        families = [validate(bundle)]
    elif not set(FAMILIES).issubset(bundle['models']):
        raise ValueError('Export requires a joint calibration bundle')
    else:
        families = FAMILIES
    bundle_digest = sha(bundle_path)
    complete_path = bundle_path.parent / 'complete.json'
    complete = json.loads(complete_path.read_text()) if complete_path.exists() else {}
    if complete and (not complete.get('complete') or complete['files'].get(bundle_path.name) != bundle_digest):
        raise ValueError('Fitted source bundle checksum differs')
    paths = {}
    for family in families:
        folder = model_root / MODEL_FOLDERS[family] / 'weights' / experiment
        destination = folder / bundle_path.parent.name
        path = destination / 'model.json'
        if path.exists():
            _, checkpoint = load_index(path, family)
            index = json.loads(path.read_text())
            if index['source']['bundle_sha256'] != bundle_digest:
                raise ValueError('Existing weights belong to another fit: ' + str(path))
            paths[family] = path
            _catalogue(folder, family)
            _thermal_parameters(model_root, family, experiment, bundle_path.parent.name, path)
            continue
        destination.mkdir(parents=True, exist_ok=True)
        weights = destination / 'weights.pkl'
        pending = destination / 'model.pending.json'
        if weights.exists():
            if not pending.exists():
                raise ValueError('Unindexed weights lack a verifiable pending index: ' + str(weights))
            staged_index = json.loads(pending.read_text())
            if staged_index['source']['bundle_sha256'] != bundle_digest:
                raise ValueError('Pending weights belong to another fit: ' + str(weights))
            load_index(pending, family)
            pending.replace(path)
            _catalogue(folder, family)
            _thermal_parameters(model_root, family, experiment, bundle_path.parent.name, path)
            paths[family] = path
            continue
        checkpoint = dict(checkpoint_format=FORMAT, version=VERSION, families=[family],
            stage_order=list(STAGES), models={family: bundle['models'][family]},
            links={family: bundle['links'][family]})
        validate(checkpoint)
        temporary = weights.with_name('weights.pkl.tmp')
        with temporary.open('wb') as stream:
            pickle.dump(checkpoint, stream, protocol=pickle.HIGHEST_PROTOCOL)
        receipts = bundle.get('receipts', {})
        selected = {key: value for key, value in receipts.get('selected', {}).get(family, {}).items()
            if key != 'candidates'}
        source = dict(fit_directory=os.path.relpath(bundle_path.parent, destination),
            bundle_sha256=bundle_digest, case=complete.get('case', dict(name=bundle_path.parent.name)))
        if complete:
            source['complete_sha256'] = sha(complete_path)
            source['dataset_manifest_sha256'] = complete['signature']['dataset_manifest_sha256']
        index = dict(format=FORMAT, model_version=VERSION, family=family,
            stage_order=list(STAGES), weights='weights.pkl', weights_sha256=sha(temporary), source=source,
            calibration=dict(joint_weight=receipts.get('joint_weight'), seed=receipts.get('seed'),
                max_updates=receipts.get('max_updates'), selected=selected))
        _json(pending, index)
        temporary.replace(weights)
        pending.replace(path)
        load_index(path, family)
        _catalogue(folder, family)
        _thermal_parameters(model_root, family, experiment, bundle_path.parent.name, path)
        paths[family] = path
    return paths


def export_bundle(bundle_path, *, model_root=None, experiment=None):
    return _export(bundle_path, model_root=model_root, experiment=experiment)


def export_checkpoint(bundle_path, *, model_root=None, experiment=None):
    """Export one explicitly calibrated family, including its baseline parameters."""
    paths = _export(bundle_path, model_root=model_root, experiment=experiment, single=True)
    return next(iter(paths.values()))


def export_release(base, *, model_root=None, experiment=None):
    from .runner import design
    from .provenance import verify_existing_case
    base = release_directory(base).resolve()
    result = {}
    for case in design():
        folder = base / 'fits' / case.name
        verify_existing_case(folder, dataset_manifest=(dataset_file(base, 'manifest.json')))
        result[case.name] = export_bundle(folder / 'bundle.pkl', model_root=model_root,
            experiment=experiment or base.name)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT / 'data/simulation_results' / VERSION)
    parser.add_argument('--model-root', type=Path, default=ROOT / 'model')
    parser.add_argument('--experiment')
    args = parser.parse_args()
    cases = export_release(args.source, model_root=args.model_root, experiment=args.experiment)
    print(json.dumps(dict(complete=True, cases=len(cases), models_per_case=len(FAMILIES),
        checkpoints=sum(len(value) for value in cases.values()))))
