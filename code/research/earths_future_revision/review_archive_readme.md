# Maize phenology reproducibility package for Earth’s Future peer review

Yao et al. (2026), *Residual learning improves heat-exposure estimation for European maize*. Review snapshot dated 20 November 2026.

This archive is prepared for confidential access by the editors and reviewers through the journal submission workflow. Use the exact version supplied with the manuscript. The review snapshot has no public archival identifier. The source datasets retain their original public access and reuse terms.

## Verify and replay

Extract the ZIP into an empty directory. Allow about 4 GB for the extraction and additional space for a separate replay copy. Python 3.12 and the dependencies in `requirements.lock.txt` were used. The package includes the environment specification. Install those dependencies using a package index or local wheel cache before running the offline workflow.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock.txt
PYTHONPATH=code:. python reproduce.py --verify
```

The verification command checks the SHA-256 inventory, numerical source and output receipts, manuscript scope, and figure images and workbooks in the extraction. It writes a verification report under `paper/`. The saved receipts preserve the paths recorded at analysis time. The verifier resolves those paths inside the extraction.

To reconstruct the selected numerical analyses, run the following command from a separate, fresh extraction. It checks the snapshot before rebuilding and writes new evidence tables and receipts into that copy. Keep the first extraction for release verification and comparison. Runtime and generated file hashes may vary with the platform or gzip timestamps.

```sh
PYTHONPATH=code:. JOINT_EUROPE_DEVICE=cpu python reproduce.py --metrics
```

The replay computes historical and held-out metrics using the frozen predictions and observation operators, recomputes the pooled weather analysis, and summarizes climate responses from the verified saved climate exposure arrays. The continuous baseline and SSP forcing used to generate those arrays is included for inspection. The saved temperature-pulse response summaries, feature-path attribution table and replay checks are verified as frozen evidence from the original fitted-model experiment. The replay uses a CPU and performs no fitting, provider retrieval, new climate-season inference, or manuscript rendering. The broader development repository retains the older work needed for its manuscript-rendering and historical test workflows.

The yield sensitivity uses the published early grain-filling heat coefficient of [Butler and Huybers (2015)](https://doi.org/10.1088/1748-9326/10/3/034009). The archive includes the selected stage dates and computed heat doses. To replay the calculation from the archived stages and daily weather, run this command from the extraction root.

```sh
PYTHONPATH=code:. python -m research.earths_future_revision.yield_sensitivity \
  --archived-stages data/simulation_results/earths_future_revision_20261101/two_model_revision_20261113/yield_sensitivity_20261121/stage_dates.npz \
  --output outputs/yield_replay
```

## Contents and lineage

| Path | Contents |
| --- | --- |
| `data/phen_ob/site.csv` and `data/phen_ob/phen_ob.csv.gz` | Shared sites and compiled phenology input, with `site_id` links, planting sequence and observation identifiers, dates, harmonized stages, and observation type. |
| `data/phen_ob/iowa_beta_qc_20261029/` and `data/phen_ob/dwd_c2d2_iowa_qc_20261029/` | Prepared model tables, source-tagged record identities, native event and assessment definitions, harmonization and exclusion audits, and cohort receipts. Stage occupancy describes the stage assessed on a visit date. Dated events use the original onset criteria. |
| `data/weather/` | Three daily HDF5 stores with source receipts and shared site links. Historical is ERA5-Land. Baseline and SSP use five NEX-GDDP-CMIP6 models. Calendar continuation, units, weather axes and checksums are documented alongside the stores. |
| `model/linear_thermal/weights/` and `data/simulation_results/` | Frozen linear thermal parameters, saved residual fits, split memberships, and checked schedules and fitting receipts. The original schedule and projection intermediates preserve their original axes for hash verification. The published analyses select the linear thermal and linear residual ML components and evaluate the combined observation cohort. |
| `data/simulation_results/earths_future_revision_20261101/` | Verified historical, climate, pooled weather and fitted-model temperature-pulse results, with observation criteria and native target definitions. |
| `paper/`, `code/`, `model/`, and `simulation/` | Manuscript and supplement, per-figure workbooks and lineage, reader and replay code, and modelling implementations. |

`historical.h5` contains the frozen input arrays used by the fitted models. The small archive scope retains the exact original NPZ member in a provenance subarchive to verify its pre-consolidation hash. The release includes the consolidated weather stores and their manifests, source and QC lineage, and exact analysis inputs and outputs. Full upstream archives and unrelated analyses remain in their source locations.

## Source attribution and terms

- Deutscher Wetterdienst Climate Data Center (DWD CDC) supplied phenology event dates. The compiled files retain source identities and include filtering, quality-control and stage-code harmonization. The DWD CDC open-data terms apply under CC BY 4.0. [DWD CDC observations](https://opendata.dwd.de/climate_environment/CDC/observations_germany/phenology/), [DWD CDC terms of use](https://opendata.dwd.de/climate_environment/CDC/Terms_of_use.pdf), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- Hughes et al. (2023), *C2D2: An Open-Source, Pan-European, Harmonised Crop Development Database for Use in Regulatory Pesticide Exposure Modelling and Risk Assessment*, version 2.0.0, supplied maize growth-stage assessments. The harmonized C2D2 records are adapted through filtering, de-duplication and stage crosswalks and retain CC BY-SA 4.0. The cited dataset contains the original database and protocol metadata. [C2D2 v2.0.0](https://doi.org/10.5281/zenodo.8393135), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
- The historical store contains modified Copernicus Climate Change Service information (2026). The authors extracted ERA5-Land UTC daily minima and maxima at the retained cells, converted to °C and calculated the mean channel. Neither the European Commission nor ECMWF is responsible for subsequent use of the Copernicus information or data. [ERA5-Land product](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-land), [Daily aggregates and licence terms](https://developers.google.com/earth-engine/datasets/catalog/ECMWF_ERA5_LAND_DAILY_AGGR#terms-of-use).
- NASA NEX-GDDP-CMIP6 supplied baseline and future daily forcing. The stores contain point extractions with model, scenario and interpolation metadata. Provider terms specify CC0 1.0 for NEX-GDDP-CMIP6 output. [Thrasher et al. (2022)](https://doi.org/10.1038/s41597-022-01393-4), [NASA collection](https://www.nccs.nasa.gov/data-collections/nex-gddp-cmip6/), [Catalogue terms](https://developers.google.com/earth-engine/datasets/catalog/NASA_GDDP-CMIP6#terms-of-use).
- The zone classifications are derived from Marc J. Metzger (2018), *The Environmental Stratification of Europe*, EnS v8, University of Edinburgh, under CC BY 4.0. Country outlines are Natural Earth public-domain vectors. [EnS v8 data](https://doi.org/10.7488/ds/2356), [Natural Earth terms](https://www.naturalearthdata.com/about/terms-of-use/).

The study code, fitted artifacts and derived evidence accompany the manuscript for review and reproducibility. Original provider permissions continue to apply to their source material. The authors assign no additional blanket licence to the snapshot. Third-party software and cartographic assets retain their own terms.
