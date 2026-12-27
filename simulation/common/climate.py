"""Model-specific SSP projections from local daily climate archives and model/ weights."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from model.api import predict
from model.common.artifacts import sha
from model.common.schema import STAGES, VERSION, MODEL_FOLDERS
from .climate_inputs import build_inputs, climate_year
from .weather_store import store_path,verify_store
from .data import CLIMATE_RAW, SSP_SOURCE, MODEL_ROOT
from .workflows import read_model, output_directory, require_new, write_json

GCMS = ('ACCESS-CM2', 'CNRM-CM6-1', 'IPSL-CM6A-LR', 'MIROC6', 'MPI-ESM1-2-HR')
SCENARIOS = ('ssp245', 'ssp585')
HISTORICAL = tuple(range(1995, 2015))
FUTURE = tuple(range(2041, 2061))


def _inputs(gcm, scenario, year, sites, raw):
    if gcm not in GCMS or scenario not in ('historical', *SCENARIOS):
        raise ValueError('Unsupported archived GCM or scenario')
    continuation = 'ssp245' if scenario == 'historical' and year == 2014 else scenario
    first = climate_year(gcm, scenario, year, raw)
    second = climate_year(gcm, continuation, year + 1, raw)
    if not np.array_equal(first[2], second[2]):
        raise ValueError('Climate cells changed between years')
    weather, context, valid = build_inputs(sites, np.concatenate([first[0], second[0]]),
        np.concatenate([first[1], second[1]], axis=1), first[2], year)
    return weather, context, valid, [first[3], second[3]]


def _simulate(family, gcm, scenario, year, *, sites=None, sites_path=None, raw=CLIMATE_RAW,
              model_root=MODEL_ROOT, experiment=VERSION):
    sites_path = Path(sites_path) if sites_path is not None else SSP_SOURCE / 'sites.csv'
    sites = pd.read_csv(sites_path) if sites is None else sites.copy().reset_index(drop=True)
    required = {'case', 'weather_cell', 'gddp_cell', 'latitude', 'sowing_doy', 'mat_c', 'dtr_c'}
    if not required.issubset(sites) or not len(sites):
        raise ValueError('Nonempty site table with fixed planting dates, context and fit cases required')
    weather, context, valid, climate_hashes = _inputs(gcm, scenario, int(year), sites, raw)
    schedules = np.full((len(sites), len(STAGES)), np.nan, dtype=np.float32)
    checkpoints = {}
    for case in sites.case.unique():
        model, path = read_model(family, case, experiment=experiment, model_root=model_root)
        checkpoints[case] = dict(path=str(path), sha256=sha(path))
        ids = np.flatnonzero(valid & sites.case.eq(case).to_numpy())
        if not len(ids):
            continue
        local = sites.iloc[ids].reset_index(drop=True)
        local['u'] = np.arange(len(ids))
        local['site'] = local.weather_cell
        values = predict(model, weather[ids], np.full(len(ids), 367), context[ids], local)
        safe = np.where(np.isfinite(values), values, np.inf)
        if (np.diff(safe, axis=1) < 0).any():
            raise ValueError('Nonmonotone SSP stage predictions')
        schedules[ids] = values
    forcing={}
    for kind in (['baseline'] if scenario=='historical' else ['ssp']):
        path=store_path(kind,raw)
        if path.is_file():
            verify_store(path);forcing[str(path)]=sha(path)
    return schedules, sites, dict(climate_sha256=climate_hashes, model_indexes=checkpoints,
        consolidated_weather_sha256=forcing,climate_valid_sites=int(valid.sum()))


def simulate_year(family, gcm, scenario, year, **kwargs):
    return _simulate(family, gcm, scenario, year, **kwargs)[0]


def run(family, gcm, scenario, year, *, sites_path=None, raw=CLIMATE_RAW,
        model_root=MODEL_ROOT, experiment=VERSION, output=None):
    folder = output_directory(family, 'climate_change', experiment, output=output)
    stem = f'{gcm}_{scenario}_{int(year)}'
    target, receipt = folder / (stem + '.npz'), folder / (stem + '.json')
    require_new(target, receipt)
    dates, sites, source = _simulate(family, gcm, scenario, year, sites_path=sites_path,
        raw=raw, model_root=model_root, experiment=experiment)
    # Store the exact site identity and fixed context with each independently runnable job.
    site_file = folder / (stem + '_sites.csv.gz')
    require_new(site_file)
    sites.to_csv(site_file, index=False, compression={'method': 'gzip', 'mtime': 0})
    np.savez_compressed(target, weather_cell=sites.weather_cell.to_numpy(str),
        stage_order=np.asarray(STAGES), dates=dates)
    result = dict(complete=True, workflow='climate_change', family=family, gcm=gcm,
        scenario=scenario, year=int(year), sites=len(sites), stage_order=list(STAGES),
        date_unit='days_after_sowing', fixed_historical_context=True, fixed_sowing_doy=True,
        files={p.name: sha(p) for p in [target, site_file]}, **source)
    write_json(receipt, result)
    return result


def main(family=None):
    parser = argparse.ArgumentParser(description='SSP climate simulations from model-specific saved weights')
    if family is None:
        parser.add_argument('--family', choices=list(MODEL_FOLDERS), required=True)
    parser.add_argument('--gcm', choices=GCMS)
    parser.add_argument('--scenario', choices=('historical', *SCENARIOS))
    parser.add_argument('--year', type=int)
    parser.add_argument('--batch', action='store_true', help='Explicitly run all five GCMs and all three 20-year periods')
    parser.add_argument('--raw', type=Path, default=CLIMATE_RAW)
    parser.add_argument('--sites-path', type=Path, default=SSP_SOURCE / 'sites.csv')
    parser.add_argument('--model-root', type=Path, default=MODEL_ROOT)
    parser.add_argument('--experiment', default=VERSION)
    parser.add_argument('--output', type=Path)
    args = vars(parser.parse_args())
    family = args.pop('family', family)
    batch = args.pop('batch')
    gcm, scenario, year = (args.pop(name) for name in ['gcm', 'scenario', 'year'])
    if batch:
        if any(value is not None for value in [gcm, scenario, year]):
            parser.error('--batch cannot be combined with --gcm, --scenario or --year')
        for model in GCMS:
            for pathway, years in [('historical', HISTORICAL), ('ssp245', FUTURE), ('ssp585', FUTURE)]:
                for season in years:
                    print(json.dumps(run(family, model, pathway, season, **args)), flush=True)
    else:
        if any(value is None for value in [gcm, scenario, year]):
            parser.error('Provide --gcm, --scenario and --year, or explicitly select --batch')
        print(json.dumps(run(family, gcm, scenario, year, **args)))
