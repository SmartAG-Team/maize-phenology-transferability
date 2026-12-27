"""Data categories, legacy provenance and split observation/weather loading."""
from simulation.common.weather_store import open_native_inputs
from pathlib import Path
import json
import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[2]
EXPERIMENT='iowa_beta_qc_20261029'


def test_data_has_exactly_the_five_requested_directory_categories():
    assert {p.name for p in (ROOT/'data').iterdir() if p.is_dir()}=={
        'phen_ob','weather','raw','simulation_results','other'}


def test_prepared_observations_and_weather_are_separate_and_loadable():
    from data_paths import dataset_file,SIMULATION_RESULTS
    from simulation.common.data import load_dataset
    base=SIMULATION_RESULTS/EXPERIMENT
    assert dataset_file(base,'labels.csv.gz')==ROOT/'data/phen_ob'/EXPERIMENT/'labels.csv.gz'
    assert dataset_file(base,'native_inputs.npz')==ROOT/'data/weather'/EXPERIMENT/'native_inputs.npz'
    assert not (base/'data').exists()
    data=load_dataset(base)
    assert data.raw.shape==(53049,367,3) and len(data.labels)==220281


@pytest.mark.parametrize('old,new',[
 ('data/results/iowa_beta_qc_20261029/fits/random_f0_w0.25/bundle.pkl','data/simulation_results/iowa_beta_qc_20261029/fits/random_f0_w0.25/bundle.pkl'),
 ('data/results/iowa_beta_qc_20261029/data/labels.csv.gz','data/phen_ob/iowa_beta_qc_20261029/labels.csv.gz'),
 ('data/results/iowa_beta_qc_20261029/data/native_inputs.npz','data/weather/iowa_beta_qc_20261029/native_inputs.npz'),
 ('data/results/iowa_beta_qc_20261029/weather/daily','data/weather/iowa_beta_qc_20261029/daily'),
 ('data/derived/dwd_c2d2_iowa_qc_20261029/phenology_observations.csv','data/phen_ob/dwd_c2d2_iowa_qc_20261029/phenology_observations.csv'),
 ('data/derived/europe_en_zones/reference_cell_en_zones.csv','data/other/environmental_zones/reference_cell_en_zones.csv'),
 ('data/provenance/source_before_model_simulation_20261101/source.zip','data/other/provenance/source_before_model_simulation_20261101/source.zip'),
 ('data/study_dataset/native_inputs.npz','data/weather/study_dataset/native_inputs.npz'),
 ('data/raw/c2d2/c2d2_maize_processed_native.csv.gz','data/raw/c2d2/c2d2_maize_processed_native.csv.gz')])
def test_recorded_paths_resolve_without_legacy_directory_aliases(old,new):
    from data_paths import resolve_legacy_path
    assert resolve_legacy_path(ROOT/old)==ROOT/new
    assert resolve_legacy_path(old)==ROOT/new


def test_legacy_checkpoint_provenance_resolves_after_data_move():
    from model.common.checkpoints import fit_directory
    from simulation.common.data import checkpoint_path
    path=checkpoint_path('residual_MLP','random_f0_w0.25')
    index=json.loads(path.read_text())
    assert 'data/results/' in index['source']['fit_directory']
    assert fit_directory(path)==ROOT/'data/simulation_results'/EXPERIMENT/'fits/random_f0_w0.25'
    assert (fit_directory(path)/'memberships.csv.gz').exists()


def test_external_prepared_data_layout_is_supported(tmp_path):
    from data_paths import dataset_file,weather_directory,resolve_legacy_path
    assert dataset_file(tmp_path,'labels.csv.gz')==tmp_path/'data/labels.csv.gz'
    assert dataset_file(tmp_path,'native_inputs.npz')==tmp_path/'data/native_inputs.npz'
    assert weather_directory(tmp_path)==tmp_path/'weather'
    assert resolve_legacy_path(tmp_path/'data/results/custom')==tmp_path/'data/results/custom'


def test_copying_weather_archives_preserves_filtered_target_arrays(tmp_path):
    from observations.weather_inputs import copy_weather_archive
    source,target=tmp_path/'parent',tmp_path/'cleaned'
    for base in [source,target]:(base/'weather').mkdir(parents=True)
    np.savez(source/'weather/native_inputs.npz',raw=np.zeros((5,3,3)))
    np.savez(target/'weather/native_inputs.npz',raw=np.ones((4,3,3)))
    (source/'weather/reference_manifest.json').write_text('{"reference":true}')
    copy_weather_archive(source,target)
    with np.load(target/'weather/native_inputs.npz') as z:
        assert z['raw'].shape==(4,3,3) and (z['raw']==1).all()
    assert (target/'weather/reference_manifest.json').read_text()=='{"reference":true}'


@pytest.mark.parametrize('canonical',[False,True])
def test_weather_replay_accepts_canonical_manifest_keys(canonical):
    import pandas as pd
    from data_paths import dataset_file,SIMULATION_RESULTS,resolve_legacy_path
    from research.iowa_beta_qc.exposure import _replay_example_weather
    base=SIMULATION_RESULTS/EXPERIMENT
    row=pd.read_csv(dataset_file(base,'units.csv.gz'),nrows=1).iloc[0]
    with open_native_inputs(dataset_file(base,'native_inputs.npz')) as z:tmax=z['raw'][0,:3,1]
    manifest=json.loads(dataset_file(base,'manifest.json').read_text())
    if canonical:
        manifest['weather_input_sha256']={str(resolve_legacy_path(k)):v for k,v in manifest['weather_input_sha256'].items()}
    assert _replay_example_weather(base,row,tmax,manifest,{})['all_daily_Tmax_equal']
    manifest['weather_input_sha256']={key:'0'*64 for key in manifest['weather_input_sha256']}
    with pytest.raises(ValueError,match='checksum'):
        _replay_example_weather(base,row,tmax,manifest,{})


def test_modelwise_validation_resolves_an_old_checkpoint_argument(tmp_path):
    from simulation.linear_thermal.validation import run
    old=ROOT/'data/results/iowa_beta_qc_20261029/fits/random_f0_w0.25/model/T/model.json'
    report=run(artifact=old,limit=2,output=tmp_path/'metrics.json')
    assert report['case']=='random_f0_w0.25' and report['test_units']==2
    assert Path(report['model_index']).is_file()


def test_archived_data_source_remains_verifiable_at_its_original_path():
    from simulation.provenance import verify_recorded_hash
    migration=json.loads((ROOT/'data/other/layout_migration_20261101.json').read_text())
    archived=[r for r in migration['files'] if 'archive_member' in r]
    assert len(archived)==16
    for row in archived:
        assert not (ROOT/row['archive_member']).exists()
        assert verify_recorded_hash(ROOT/row['old'],row['sha256'])


def test_validation_json_output_uses_the_canonical_parent():
    from tempfile import TemporaryDirectory
    from data_paths import SIMULATION_RESULTS
    from simulation.linear_thermal.validation import run
    parent=SIMULATION_RESULTS/'model_simulations';parent.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix='layout_test_',dir=parent) as directory:
        actual=Path(directory)/'metrics.json'
        old=ROOT/'data/results/model_simulations'/Path(directory).name/'metrics.json'
        result=run(limit=1,output=old)
        assert actual.is_file() and result['test_units']==1
        assert not (ROOT/'data/results').exists()


def test_the_active_paper_has_one_canonical_directory(tmp_path):
    from data_paths import paper_directory,resolve_legacy_path,SIMULATION_RESULTS
    assert paper_directory(SIMULATION_RESULTS/EXPERIMENT)==ROOT/'paper'
    assert resolve_legacy_path(ROOT/'data/results'/EXPERIMENT/'paper/manuscript.docx')==ROOT/'paper/manuscript.docx'
    assert paper_directory(tmp_path)==tmp_path/'paper'
