# Model-wise calibration, validation and simulation

Every retained model has the same runnable workflow layout. Model implementations, fitted weights and thermal parameters are loaded from `model/`. The common site, phenology and daily-mean weather tables are read from `data/`; the same verified forcing cache supplies every model. SSP forcing is also shared across models.

Additional manuscript sensitivities are implemented in `code/research/earths_future_revision/`. These preserve the original primary fits and add source-only curvature/calendar calibration, a refitted warm-weather holdout, observation-operator restrictions, explicit projection-support accounting and daily SSP heat-exposure calculations. Their data, fitted controls, cache contracts and receipts are stored under `data/simulation_results/earths_future_revision_20261101/`. The root `reproduce.py` selects the active manuscript revision automatically.

```text
simulation/
  linear_thermal/
    calibration.py     select and refit this model on a declared sampling split
    validation.py      independent test MAE, bias and prediction availability
    historical.py      historical stage-date simulations
    climate_change.py  SSP climate-forced stage-date simulations
    sensitivity.py     fixed-model weather/context temperature perturbations
    README.md
  beta_thermal/        same five workflows
  random_forest/       same five workflows
  mlp/                 same five workflows
  transformer/         same five workflows
  common/
    data.py            prepared input reader; paths to model-specific weights
    workflows.py       dataset-level calibration, validation and historical runs
    climate.py         SSP simulation and explicit ensemble batch execution
    climate_inputs.py  daily climate calendars, planting windows, period contrasts
    sensitivity.py     fixed-model temperature experiments
    metrics.py         signed errors for dates and growth stage assessments
    ...                shared objectives, selection and excluded-group teachers
  calibration.py       shared orchestration; supports one selected model or all five
  checkpoints.py       export actual fitted parameters into matching model folders
  runner.py            whole-group random, spatial and temporal sampling
  validation.py        independent audit of original saved fits and weather prefixes
  provenance.py        original-source and fitted-receipt verification
```

## Inputs and fitted models

| Resource | Default path |
| --- | --- |
| Shared sites | `data/phen_ob/site.csv` |
| Shared phenology observations | `data/phen_ob/phen_ob.csv.gz` |
| Continuous historical weather and frozen model-input cache | `data/weather/historical.h5` |
| Daily climate-model baseline | `data/weather/baseline.h5` |
| Daily SSP2-4.5 and SSP5-8.5 forcing | `data/weather/ssp.h5` |
| Saved split membership | Fit directory recorded in each model's checkpoint index |
| Actual model weights | `model/<model>/weights/<experiment>/<case>/weights.pkl` |
| Checkpoint metadata and checksum | Beside weights, in `model.json` |
| Readable thermal parameters | `model/linear_thermal/parameters.json`, `model/beta_thermal/parameters.json` |
| SSP site coordinates, sowing dates and reference climate | `data/simulation_results/iowa_ssp_20261030/sites.csv` |
| Original annual forcing and receipts | `data/other/provenance/weather_consolidation_20261101/source.zip` |

The five folder names are `linear_thermal`, `beta_thermal`, `random_forest`, `mlp` and `transformer`. Model family identifiers remain `T`, `nonlinear_T`, `residual_RF`, `residual_MLP` and `thermal_transformer` in numerical files.

Calibration selects and refits the requested model with the same source-only selection procedure used by the joint runner. RF and MLP also calibrate their beta baseline and excluded-group teachers. Transformer initializes its thresholds from calibrated linear thermal development. Unrelated models are not fitted. Each thermal model retains one overall stage-threshold vector per split, without zonal calibration. A new explicit experiment name is required; an existing checkpoint cannot be overwritten.

`runner.design()` defines eleven published cases: `random_f0_w0.25` through `random_f4_w0.25`, `spatial_f0_w0.25` through `spatial_f4_w0.25`, and `temporal_f0_w0.25_before2011`. All fitting and tuning observations belong to source groups. Temporal fitting restricts both observations and weather to before 2011. The original 2016 fit remains available only for provenance audits.

## Run one model

Run from the repository root. Replace `beta_thermal` with any of the five model folders.

```sh
# New calibration; export parameters to model/beta_thermal/weights/my_experiment/.
PYTHONPATH=code:. JOINT_EUROPE_DEVICE=cpu .venv/bin/python -m simulation.beta_thermal.calibration \
  --experiment my_experiment --case spatial_f0_w0.25 --steps 320

# Independent evaluation of the paper's saved beta model.
PYTHONPATH=code:. JOINT_EUROPE_DEVICE=cpu .venv/bin/python -m simulation.beta_thermal.validation \
  --case spatial_f0_w0.25

# Historical stage schedules on saved independent test units.
PYTHONPATH=code:. JOINT_EUROPE_DEVICE=cpu .venv/bin/python -m simulation.beta_thermal.historical \
  --case spatial_f0_w0.25

# One real SSP-forced season; uses only local climate archives.
PYTHONPATH=code:. JOINT_EUROPE_DEVICE=cpu .venv/bin/python -m simulation.beta_thermal.climate_change \
  --gcm ACCESS-CM2 --scenario ssp585 --year 2041

# Separate changes in daily temperature and historical climate context.
PYTHONPATH=code:. JOINT_EUROPE_DEVICE=cpu .venv/bin/python -m simulation.beta_thermal.sensitivity \
  --case spatial_f0_w0.25
```

Use `--experiment my_experiment` for applications of newly fitted checkpoints. SSP simulation requires a checkpoint for every spatial case listed in its site table. Each module supports `--help`. Historical, validation and sensitivity runs accept `--limit N` for a labelled sample and `--artifact PATH` for an explicit checkpoint. `--data` selects another prepared release with the same schema. Array-level `historical.simulate(...)`, `sensitivity.simulate(...)` and `climate_change.simulate_year(...)` return predictions without writing files.

SSP `--batch` explicitly runs all five GCMs, historical 1995–2014 and both SSP2-4.5/SSP5-8.5 periods in 2041–2060. No files are downloaded. The 367-day weather windows preserve the daily calendar and fixed site-specific planting dates. Temperature extremes are sorted only at prediction time; original provider values remain unchanged. Historical climate context stays fixed. The historical 2014 window continues with SSP2-4.5 weather in 2015, following the archived experiment. Stages that do not occur within the available window remain unavailable.

## Outputs and evaluation

Default outputs are separate from published results:

```text
data/simulation_results/model_simulations/<experiment>/<model>/
  calibration/<case>/    source fit, membership, calibration receipt
  validation/<case>/     metrics.json
  historical/<case>/     stage_dates.npz, stage_dates.csv.gz, receipt.json
  climate_change/        GCM_scenario_year.npz, site table, receipt per season
  sensitivity/<case>/    scenarios.npz, receipt.json
```

`--output` selects a fresh directory elsewhere. Existing workflow files are not replaced, and outputs cannot target observation archives, previous result releases, model/source directories or the paper. Calibration exports its deployable weights to the matching `model/` folder; inference reads those weights directly. Source fit pickles under `data/` retain calibration provenance.

Validation reports MAE and bias in days, with simulated minus observed as the sign convention. A growth stage assessment inside its simulated stage interval has zero error. Unavailable predictions are counted separately. Historical NPZ/CSV files retain unit identifiers and the seventeen stage times in days after sowing; SSP files retain weather-cell identifiers and stage order. Receipts identify input/checkpoint checksums and output files. The sensitivity archive records the two temperature increments for every scenario.

The main eleven-fit runner and export/audit tools remain available:

```sh
# Audit original fits, source groups and temporal weather prefixes without training.
PYTHONPATH=code:. JOINT_EUROPE_DEVICE=cpu .venv/bin/python -m simulation.validation \
  --output data/simulation_results/iowa_beta_qc_20261029 --sample 32 \
  --report-dir outputs/simulation_validation

# Verify/reuse existing fitted weights; no optimization.
PYTHONPATH=code:. .venv/bin/python -m simulation.checkpoints \
  --source data/simulation_results/iowa_beta_qc_20261029
```

`calibration.fit_bundle(..., family=...)` retains the original array/table schema and accepts a single family; omitting `family` runs all five. Internal `visits` fields preserve the source schema for growth stage assessments. `tests/data/before_reorganization.npz` retains independent prediction references from the original fits. Superseded source bytes remain in the checked [provenance archive](../data/other/provenance/source_before_model_simulation_20261101/). Existing paper results are unchanged by this source reorganization.

The shared site and observation tables link through `site_id`. Each daily weather store has an explicit site-to-weather-cell index and a continuous date axis. Phenology rows retain an observation identifier and planting-sequence identifier. `simulation.common.shared_data` exports and checks these tables; `load_dataset` joins them to the preserved calibration provenance and reads the single frozen cache within historical.h5. `weather_store.read_year` reads daily historical or climate periods from the corresponding file after verifying its external checksum. All model-wise commands follow this same reader.
