"""Fixed-model temperature sensitivity, with explicit weather/context perturbations."""

from data_paths import dataset_file
import json
import numpy as np
from model.api import predict
from model.common.artifacts import sha
from model.common.checkpoints import fit_directory
from model.common.schema import STAGES, VERSION
from .data import BASE, DEFAULT_CASE, MODEL_ROOT, load_dataset
from .perturbations import intervene
from .workflows import read_model, test_ids, output_directory, require_new, write_json, parser, shared_input_provenance

SCENARIOS = {'baseline': (0., 0.), 'weather_minus2': (-2., 0.), 'weather_minus1': (-1., 0.),
    'weather_plus1': (1., 0.), 'weather_plus2': (2., 0.), 'context_plus2': (0., 2.), 'both_plus2': (2., 2.)}


def simulate(family, raw, lengths, context, units, *, case=DEFAULT_CASE, experiment=VERSION,
             model_root=MODEL_ROOT, artifact=None, scenarios=None, ids=None):
    model, _ = read_model(family, case, experiment=experiment, model_root=model_root, artifact=artifact)
    answer = {}
    for name, (weather_delta, climate_delta) in (SCENARIOS if scenarios is None else scenarios).items():
        if not np.isfinite([weather_delta, climate_delta]).all():
            raise ValueError('Finite temperature increments required')
        weather, climate = intervene(raw, context, weather_delta, climate_delta)
        answer[name] = predict(model, weather, lengths, climate, units, ids)
    return answer


def run(family, *, case=DEFAULT_CASE, data=BASE, experiment=VERSION, model_root=MODEL_ROOT,
        artifact=None, output=None, limit=None, scenarios=None):
    dataset = load_dataset(data)
    _, index = read_model(family, case, experiment=experiment, model_root=model_root, artifact=artifact)
    case = fit_directory(index).name
    ids = test_ids(dataset, index, limit)
    folder = output_directory(family, 'sensitivity', experiment, case=case, output=output)
    target, receipt = folder / 'scenarios.npz', folder / 'receipt.json'
    require_new(target, receipt)
    # Restrict arrays to requested units before allocating perturbations.
    units = dataset.units.iloc[ids].reset_index(drop=True).copy()
    units['u'] = np.arange(len(units))
    dates = simulate(family, dataset.raw[ids], dataset.lengths[ids], dataset.context[ids], units,
        case=case, experiment=experiment, model_root=model_root, artifact=index, scenarios=scenarios)
    np.savez_compressed(target, u=ids, stage_order=np.asarray(STAGES), **dates)
    result = dict(complete=True, family=family, workflow='sensitivity', case=case, units=len(ids), sampled=limit is not None,
        scenarios=SCENARIOS if scenarios is None else scenarios, increment_unit='degree_Celsius',
        scenario_columns=['daily_weather_increment', 'historical_mean_temperature_increment'],
        dataset_manifest_sha256=sha((dataset_file(dataset.base, 'manifest.json'))),
        model_index=str(index), model_index_sha256=sha(index),
        historical_context_fixed_except_explicit_context_scenarios=True, files={target.name: sha(target)},
        **shared_input_provenance(dataset))
    write_json(receipt, result)
    return result


def main(family):
    result = run(family, **vars(parser(family, 'sensitivity').parse_args()))
    print(json.dumps(result))
