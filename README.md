# Maize phenology across Europe

This repository contains the current Earth’s Future manuscript comparing a linear thermal maize phenology model (`T`) with an MLP residual correction of the same frozen base (`linear_MLP`). The modelling cohort contains 220,281 observations assigned to 17 harmonized outputs at 4,530 observation locations. Native biological criteria remain distinct from these labels. Eleven matched random, spatial and later-year cases retain their calibration memberships; the temporal cutoff is 2011.

The approved [two-model Results plan](docs/superpowers/plans/2026-11-13-two-model-results-plan.md) centres the study on held-out flowering-proxy-to-milk heat-exposure error. Residual correction reduces mean ≥30 °C exposure error by approximately 25% in spatial and later-year validation, while some locations worsen and gains vary across regions and weather conditions. The frozen linear fits and verified residual fits are reused; a publication rebuild does not train models.

Current evidence is under `data/simulation_results/earths_future_revision_20261101/two_model_revision_20261113/`. Historical application uses 52,671 common sequences at 4,521 observation locations; future applications retain 4,030 complete 0.1° ERA5-Land cells and five GCMs under both SSPs. The primary exposure family contains two comparisons, with ten-zone regional families separately within each design. Symmetric fixed-weather accounting partitions exposure-error reduction into date and duration contributions. Historical validation, simulated exposure levels and future projection consequences remain distinct. Location summaries do not use crop-area weights and do not validate crop injury, yield loss or future predictive accuracy.

`PYTHONPATH=code:. .venv/bin/python reproduce.py --verify` checks the active revision. `--paper` rebuilds seven main and five supplementary figures, their plotting workbooks, manuscript and supplement; `--metrics` reconstructs selected two-model evidence from saved fits. The workflow uses verified local weather without downloads or new fitting. Original observations, fitted artifacts and prior evidence remain preserved internally.

## Current files

| Folder | Purpose |
| --- | --- |
| [paper/](paper/) | Current manuscript and supplementary material, figures and plotting workbooks. |
| [model/](model/README.md) | General model implementations and preserved fitted parameters; the publication reports linear thermal and its MLP correction. |
| [simulation/](simulation/README.md) | Model-wise calibration, validation, historical, SSP and sensitivity workflows. |
| [data/](data/README.md) | Shared tables, raw inputs and current simulation results. |
| `code/` | Observation processing, analysis, publication rendering and tests. |
| `outputs/` | Disposable outputs from new runs; no required study inputs. |

`paper/` is the single active manuscript directory. Historical releases, previous verification records and process plans are preserved in indexed ZIP archives under `data/other/provenance/`, rather than repeated working folders.

## Shared inputs

| Table | Location | Key and contents |
| --- | --- | --- |
| Site | [site.csv](data/phen_ob/site.csv) | `site_id`, `source`, `lat`, `lon` |
| Phenology | [phen_ob.csv.gz](data/phen_ob/phen_ob.csv.gz) | `observation_id`, `site_id`, `sequence_id`, `year`, `planting_date`, `date`, `stage`, `observation_type` |
| Weather | [Three continuous daily files](data/weather/README.md) | `historical.h5`, `baseline.h5`, `ssp.h5`; shared site links, dates, Tmin, Tmax and `meanT` in °C |

The reported models use the shared observations and historical weather through `simulation.common.data.load_dataset`; climate simulations use the same baseline and SSP stores. `site_id` links observations and weather to observation coordinates; the weather stores contain one continuous daily series per provider cell and explicit links to every site. `sequence_id` distinguishes planting sequences at the same location. Stage-arrival dates remain distinct from growth stage assessments. Male-flowering records do not establish female silking, and stage assessments do not establish exact onsets.

Historical forcing is continuous at all 4,285 retained weather cells from 1981-01-01 to 2026-05-22, covering all phenology observations and planting-window continuation. The climate baseline covers 1995–2014; 2015 SSP2-4.5 data explicitly continue late 2014 seasons. The SSP store covers both pathways in 2041–2060, with 2061 continuation, for all five GCMs. No years or individual sites have separate active weather files.

Original historical values and all 315 climate-year arrays were preserved exactly. Previously unrequested historical days were acquired from the same ERA5-Land source. The fitted-model input cache remains unchanged inside `historical.h5`. Independent file hashes and complete-calendar checks bind every reader to these stores. Original annual payloads and receipts remain in one indexed provenance ZIP.

## Run

Python 3.12 dependencies are recorded in `requirements.txt`, `requirements.lock.txt` and `environment.json`.

```sh
# Verify or build the shared tables from the retained current inputs.
PYTHONPATH=code:. .venv/bin/python -m simulation.common.shared_data

# Evaluate a saved linear model.
PYTHONPATH=code:. JOINT_EUROPE_DEVICE=cpu .venv/bin/python -m simulation.linear_thermal.validation \
  --case spatial_f0_w0.25 --output outputs/linear_validation

# Run the regression suite against its saved CPU references.
PYTHONPATH=code:. JOINT_EUROPE_DEVICE=cpu .venv/bin/python -m pytest -q

# Reconstruct the current study without training or downloading data.
PYTHONPATH=code:. JOINT_EUROPE_DEVICE=cpu .venv/bin/python reproduce.py --all
```

New calibration requires an explicit experiment name and writes fitted parameters into the matching `model/` folder. Full commands and input/output conventions are in [simulation/README.md](simulation/README.md).

The models predict VE, V1–V9, VT and R1–R6. MAE and bias use days and simulated minus observed as the sign convention; a growth stage assessment inside its simulated stage interval has zero temporal error. Unavailable predictions are reported separately. SSP projections retain the five-GCM ensemble, SSP2-4.5/SSP5-8.5, 2041–2060 versus 1995–2014 and fixed sowing/reference-climate inputs.

Provider attribution and terms are retained in [DATA_SOURCES.md](DATA_SOURCES.md). The public repository is https://github.com/SmartAG-Team/maize-phenology-transferability; local revisions have not been published automatically.
