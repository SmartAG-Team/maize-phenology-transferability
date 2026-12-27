"""Model-wise workflows consume model artifacts and prepared data independently."""

from simulation.common.weather_store import open_native_inputs
from data_paths import dataset_file, observation_directory
import importlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'data/simulation_results/iowa_beta_qc_20261029'
MODELS = {'linear_thermal':'T', 'beta_thermal':'nonlinear_T', 'random_forest':'residual_RF',
    'mlp':'residual_MLP', 'transformer':'thermal_transformer'}
CASE = 'spatial_f0_w0.25'


@pytest.mark.parametrize('folder', MODELS)
def test_each_model_has_runnable_scientific_workflows(folder):
    for workflow in ['calibration', 'validation', 'historical', 'climate_change', 'sensitivity']:
        module = importlib.import_module(f'simulation.{folder}.{workflow}')
        assert callable(getattr(module, 'run', None)), (folder, workflow)
        assert callable(getattr(module, 'main', None)), (folder, workflow)


@pytest.fixture(scope='module')
def native_sample():
    import torch
    torch.set_num_threads(2)
    with np.load(ROOT / 'simulation/tests/data/before_reorganization.npz') as z:
        ids=z[CASE+'__ids']
    with open_native_inputs(dataset_file(BASE, 'native_inputs.npz')) as z:
        raw,lengths,context=(z[name][ids] for name in ['raw','lengths','context'])
    units=pd.read_csv((dataset_file(BASE, 'units.csv.gz')),low_memory=False).iloc[ids].copy().reset_index(drop=True)
    units['u']=np.arange(len(units))
    return ids,raw,lengths,context,units


@pytest.mark.parametrize('folder,family', MODELS.items())
def test_historical_workflow_calls_its_model_and_matches_saved_dates(folder,family,native_sample):
    ids,raw,lengths,context,units=native_sample
    module=importlib.import_module(f'simulation.{folder}.historical')
    actual=module.simulate(raw,lengths,context,units,case=CASE)
    with np.load(ROOT/'simulation/tests/data/before_reorganization.npz') as z:
        expected=z[CASE+'__'+family]
    np.testing.assert_allclose(actual,expected,atol=1e-10,rtol=0,equal_nan=True)


@pytest.mark.parametrize('folder,family', MODELS.items())
def test_sensitivity_workflow_keeps_inputs_and_matches_direct_model(folder,family,native_sample):
    from model.api import load,predict
    ids,raw,lengths,context,units=native_sample
    original_raw,original_context=raw.copy(),context.copy()
    module=importlib.import_module(f'simulation.{folder}.sensitivity')
    scenarios=module.simulate(raw,lengths,context,units,case=CASE,
        scenarios={'baseline':(0.,0.),'weather_plus2':(2.,0.)})
    model=load(ROOT/'model'/folder/'weights'/BASE.name/CASE/'model.json')
    warm=raw.copy();warm[:,:,:2]+=2
    np.testing.assert_allclose(scenarios['weather_plus2'],predict(model,warm,lengths,context,units),atol=1e-10,rtol=0,equal_nan=True)
    np.testing.assert_array_equal(raw,original_raw)
    np.testing.assert_array_equal(context,original_context)


@pytest.mark.parametrize('folder,family', MODELS.items())
def test_climate_workflow_matches_real_archived_ssp_sample(folder,family):
    sites=pd.read_csv(ROOT/'data/simulation_results/iowa_ssp_20261030/sites.csv')
    ids=sites.groupby('case',sort=False).head(1).index.to_numpy()
    selected=sites.loc[ids].reset_index(drop=True)
    module=importlib.import_module(f'simulation.{folder}.climate_change')
    actual=module.simulate_year('ACCESS-CM2','ssp585',2041,sites=selected)
    with np.load(ROOT/'data/simulation_results/iowa_ssp_20261030/predictions/ACCESS-CM2_ssp585_2041.npz') as z:
        expected=z[family][ids]
    np.testing.assert_allclose(actual,expected,atol=3e-4,rtol=0,equal_nan=True)


def test_shared_reader_reads_the_prepared_data_and_model_paths():
    from simulation.common.data import load_dataset,checkpoint_path
    data=load_dataset(BASE)
    assert data.raw.shape==(53049,367,3)
    assert len(data.labels)==220281
    assert checkpoint_path('residual_MLP',CASE).is_relative_to(ROOT/'model/mlp')


def toy_data():
    n,h=12,90
    t=np.array([12.,16.,24.,14.,20.,28.,18.,22.,30.,13.,19.,27.])
    raw=np.full((n,h,3),12.,np.float32);raw[:,:,:2]=t[:,None,None]
    lengths=np.full(n,h);context=np.column_stack([t,np.full(n,8.),np.zeros((n,3))]).astype(np.float32)
    units=pd.DataFrame(dict(u=range(n),block=[f'g{i}' for i in range(n)],
        site=[f's{i}' for i in range(n)],site_year=[f's{i}|2020' for i in range(n)]))
    rate=22*((44-t)/14*((t-8)/22)**(22/14))**.5
    dates=pd.DataFrame([dict(u=i,head=j,observed=(j+1)*30/rate[i]-1,
        site=f's{i}',site_year=f's{i}|2020') for i in range(n) for j in range(17)])
    assessments=pd.DataFrame(columns=['u','visit_das','category_lower','category_upper','site','site_year','statistic'])
    return raw,lengths,context,units,dates,assessments


@pytest.fixture(scope='module')
def joint_toy_fit():
    from simulation.calibration import fit_bundle
    data=toy_data()
    bundle=fit_bundle(*data,np.arange(9),np.arange(9,12),steps=0)
    return data,bundle


@pytest.mark.parametrize('family', list(MODELS.values()))
def test_selected_model_calibration_avoids_fitting_unrequested_models(family,joint_toy_fit):
    from simulation.calibration import fit_bundle
    from model.api import IowaModel,predict
    from model.prediction import predict_bundle
    data,reference=joint_toy_fit
    fitted=fit_bundle(*data,np.arange(9),np.arange(9,12),steps=0,family=family)
    assert fitted['families']==[family] and set(fitted['models'])=={family}
    actual=predict(IowaModel(family,fitted),*data[:4],ids=[10,11])
    expected=predict_bundle(reference,*data[:4],ids=np.array([10,11]))[family]
    np.testing.assert_allclose(actual,expected,atol=1e-5,rtol=0,equal_nan=True)
    if family in ['T','thermal_transformer']:
        assert 'nonlinear_T' not in fitted['receipts']['selected']
    if family in ['nonlinear_T','residual_RF','residual_MLP']:
        assert 'T' not in fitted['receipts']['selected']


@pytest.fixture()
def prepared_toy(tmp_path):
    """Small prepared data release exercises real disk IO, splits and calibration."""
    from model.common.schema import VERSION
    from model.common.artifacts import sha
    raw,lengths,context,units,dates,assessments=toy_data()
    units=units.assign(unit=[f'unit{i}' for i in units.u],random_group=units.block,
        year=2020,sowing_date='2020-04-01')
    labels=dates.rename(columns={'head':'stage_index','observed':'elapsed_days'}).assign(
        observation_role='stage_onset_date')
    base=tmp_path/'prepared';folder=(observation_directory(base));folder.mkdir(parents=True)
    np.savez_compressed(folder/'native_inputs.npz',raw=raw,lengths=lengths,context=context)
    for name,frame in dict(units=units,dates=dates,visits=assessments,labels=labels).items():
        frame.to_csv(folder/(name+'.csv.gz'),index=False)
    (folder/'manifest.json').write_text(json.dumps(dict(version=VERSION,
        output_sha256={p.name:sha(p) for p in folder.iterdir() if p.is_file()})))
    return base


@pytest.mark.parametrize('folder,family', MODELS.items())
def test_model_workflows_calibrate_export_and_evaluate_separately(folder,family,prepared_toy,tmp_path):
    from model.api import load,predict
    from simulation.common.data import load_dataset
    module=importlib.import_module(f'simulation.{folder}.calibration')
    result=module.run(data=prepared_toy,experiment='toy',case='random_f0_w0.25',steps=0,
        model_root=tmp_path/'model',output=tmp_path/'calibration')
    index=Path(result['model_index'])
    assert index.is_relative_to(tmp_path/'model'/folder)
    assert set((tmp_path/'model').iterdir())=={tmp_path/'model'/folder}
    assert result['test_units']>0
    # Actual model parameters are self-contained; source fit pickle is unnecessary for inference.
    (tmp_path/'calibration/random_f0_w0.25/bundle.pkl').unlink()
    data=load_dataset(prepared_toy)
    predictions=predict(load(index),data.raw,data.lengths,data.context,data.units)
    assert predictions.shape==(12,17)
    validation=importlib.import_module(f'simulation.{folder}.validation')
    report=validation.run(data=prepared_toy,artifact=index,output=tmp_path/'evaluation')
    assert report['count']>0 and report['MAE_d']>=0
    assert report['case']=='random_f0_w0.25'
    historical=importlib.import_module(f'simulation.{folder}.historical')
    simulation=historical.run(data=prepared_toy,artifact=index,output=tmp_path/'historical')
    assert simulation['units']==result['test_units']
    assert simulation['case']=='random_f0_w0.25'
    with np.load(tmp_path/'historical/stage_dates.npz') as z:
        np.testing.assert_allclose(z['dates'],predictions[z['u']],atol=1e-5,equal_nan=True)
    sensitivity=importlib.import_module(f'simulation.{folder}.sensitivity')
    response=sensitivity.run(data=prepared_toy,artifact=index,output=tmp_path/'sensitivity',
        scenarios={'baseline':(0.,0.),'weather_plus2':(2.,0.)})
    assert response['case']=='random_f0_w0.25'
    with np.load(tmp_path/'sensitivity/scenarios.npz') as z:
        assert z['baseline'].shape==z['weather_plus2'].shape
    with pytest.raises(FileExistsError):
        module.run(data=prepared_toy,experiment='toy',case='random_f0_w0.25',steps=0,
            model_root=tmp_path/'model',output=tmp_path/'another_fit')


@pytest.mark.parametrize('relative',['data/raw/new_run','data/phen_ob/new_run','data/simulation_results/iowa_ssp_20261030/new_run',
    'model/mlp/new_run','simulation/mlp/new_run','paper/new_run'])
def test_simulation_outputs_cannot_overwrite_inputs_or_paper(relative):
    from simulation.common.workflows import output_directory
    with pytest.raises(ValueError):
        output_directory('T','historical','test',output=ROOT/relative)


def test_real_climate_job_writes_only_fresh_outputs(tmp_path):
    from simulation.beta_thermal.climate_change import run
    sites=pd.read_csv(ROOT/'data/simulation_results/iowa_ssp_20261030/sites.csv')
    ids=sites.groupby('case',sort=False).head(1).index.to_numpy()
    sites_path=tmp_path/'sites.csv';sites.iloc[ids].to_csv(sites_path,index=False)
    result=run('ACCESS-CM2','ssp585',2041,sites_path=sites_path,output=tmp_path/'projection')
    assert result['sites']==5 and len(result['model_indexes'])==5
    path=tmp_path/'projection/ACCESS-CM2_ssp585_2041.npz'
    with np.load(path) as z,np.load(ROOT/'data/simulation_results/iowa_ssp_20261030/predictions/ACCESS-CM2_ssp585_2041.npz') as original:
        np.testing.assert_allclose(z['dates'],original['nonlinear_T'][ids],atol=3e-4,equal_nan=True)
    with pytest.raises(FileExistsError):
        run('ACCESS-CM2','ssp585',2041,sites_path=sites_path,output=tmp_path/'projection')


def test_validation_accepts_original_bundle_artifact_and_uses_its_case(tmp_path):
    from simulation.beta_thermal.validation import run
    result=run(artifact=BASE/'fits/random_f0_w0.25/bundle.pkl',limit=2,output=tmp_path/'metrics.json')
    assert result['case']=='random_f0_w0.25'
    assert result['test_units']==2 and result['count']>0


def test_paper_sensitivity_adapter_rejects_an_unrelated_fit_release(tmp_path):
    from simulation.common.sensitivity_reproduction import fit_scenarios
    output=tmp_path/'projection'
    with pytest.raises(ValueError,match='paper release'):
        fit_scenarios(base=tmp_path/'different_release',out=output)
    assert not output.exists()
