# Source attribution and reuse terms

The current linked tables are `data/phen_ob/site.csv`, `data/phen_ob/phen_ob.csv.gz` and the continuous daily stores in `data/weather/`; their source bindings and checksums are in `data/other/shared_data_manifest.json`. Historical paths below identify preserved releases. Superseded working folders are indexed inside `data/other/provenance/legacy_data_20261101/archive.zip`; earlier source snapshots retain their own provenance archives.

## Active calendar-quality-controlled release

`data/simulation_results/iowa_beta_qc_20261029` contains 220,281 qualified records from the combined 231,954-row source CSV and Excel table at `data/phen_ob/dwd_c2d2_iowa_qc_20261029`. Fourteen C2D2 native records are excluded for documented stage–calendar contradictions: nine R5 and five linked vegetative assessments. Original dates, source identifiers and provider-adjusted dates remain in the exclusion audit. The exclusion rule does not use a prediction-error threshold or invent corrected dates. All twelve six-family bundles and seven calibration-control cases are refitted; retained sequences inherit their previous outer and inner group assignments.

The preceding beta-response code, source table and fits remain unchanged in the versioned archives below. The active release retains the same thermal formulation, source-specific calibration objectives and observation meanings. RF and MLP use the same final calibrated beta baseline. Post-fit interval and window decompositions reuse fixed forecasts without selecting models or changing source records. They evaluate score geometry and derived weather exposure, rather than unobserved stage arrivals or biological injury. Figure-specific workbooks and unrounded analytical CSVs retain the exact contributing records and uncertainty intervals. Original provider attribution and reuse terms remain as recorded below.

## Beta-response modelling release

`data/simulation_results/iowa_beta_20261029` retains the same corrected source table, qualified cohort, weather arrays and validation groups as the preserved point-stage release below. The 12 six-family bundles are refitted with a true normalized cardinal-temperature beta response from Yin et al. (1995), Agricultural and Forest Meteorology 77:1–16, Eq. 8b, DOI https://doi.org/10.1016/0168-1923(95)02236-Q. The fixed cardinal temperatures are 8, 30 and 44 °C; the normalized response is scaled to the shared 22 equivalent-degree-day daily peak. All 17 thermal thresholds are directly optimized under the joint date-and-visit loss; weighted DWD medians initialize only.

RF and MLP use the same calibrated beta baseline. Their nested teachers select beta curvature and positive update counts without held-out labels. Their accumulated thermal features use the corresponding beta response. The weather-sequence Transformer retains its distinct linear thermal rate. Original provider terms, observation identities and nearest-polygon EN assignments remain unchanged. Archived power-response fits are retained separately and do not provide beta-result estimates.

## Preserved power-response point-stage release

`data/simulation_results/iowa_nonlinear_20261029` contains 220,295 qualified observations from the 231,968-row source table in `data/phen_ob/dwd_c2d2_iowa_20261029`. BBCH codes use an explicit integer dictionary: 09→VE, 11→V1, 12→V2, and each subsequent leaf code through 19→V9. Code 31 is approximately V6; anatomical assumptions and nonstandard-code imputations retain separate flags and sources. Original and chronologically adjusted labels remain distinct in the audit. Two primary extension guides support the anatomical assumptions; the existing source records and provider terms remain unchanged.

RF and MLP use a jointly calibrated nonlinear thermal baseline. Nested calibration groups select each teacher's exponent and updates without its held-out labels. All 12 new bundles use the corrected cohort. Official EnS v8 Environmental Zones define regional summaries; release-local assignments and nearest-polygon provenance are in `data/en_reference_cells.csv` and `data/en_zone_provenance.json`.

## Previous seventeen-stage release

`data/simulation_results/iowa_stage_20261028` qualifies the combined 230,630-row DWD–C2D2 table for modelling. It contains 219,210 observations (191,941 DWD dates and 27,269 C2D2 visits) at 17 retained approximate Iowa point stages. Every conversion, chronology adjustment, same-stage repeat and exclusion remains traceable. C2D2 maximum-stage fields take priority on evaluation dates; mean/majority and dated application fields provide documented fallbacks. The current models retain visit states as visit observations. Earlier BBCH category/range releases below remain historical provenance.

The process baseline uses the maize response and stage template in the local OpenCropModel source, archived read-only in `code/research/iowa_stage/vendor/open_crop_model/` with original locations and SHA-256 hashes. Calibrated stage thresholds replace default season-end normalization; target-stage anchors are excluded from model inputs. The reference cardinal temperatures are 8/30/44 °C. Original OpenCropModel files remain unchanged.

The original providers retain their respective rights. Public access to this research snapshot does not create one uniform licence for all files.

## Deutscher Wetterdienst

Source: Deutscher Wetterdienst (DWD), Climate Data Center (CDC), phenological observations and daily station weather. Native identifiers, reporting definitions, observation windows and quality flags remain in the scientific evidence. Published tables and examples are selected or derived records, rather than an unmodified official archive.

The CDC terms dated May2024 specify CC BY4.0: https://opendata.dwd.de/climate_environment/CDC/Terms_of_use.pdf . Original source: https://opendata.dwd.de/climate_environment/CDC/ . Attribution and modifications remain explicit.

## Copernicus / ECMWF

The examples and climate summaries contain modified Copernicus Climate Change Service information(2026), processed through the documented ERA5-Land and AgERA5 products. The European Commission and ECMWF bear no responsibility for subsequent use of these derived data.

ERA5-Land daily aggregates: https://developers.google.com/earth-engine/datasets/catalog/ECMWF_ERA5_LAND_DAILY_AGGR . Product source: https://cds.climate.copernicus.eu/datasets/reanalysis-era5-land . Its applicable source licence and attribution terms remain in force.

AgERA5: https://cds.climate.copernicus.eu/datasets/sis-agrometeorological-indicators . The native model-weather source includes the Earth Engine collection projects/climate-engine-pro/assets/ce-ag-era5-v2/daily. AgERA5 local-day data and ERA5-Land UTC data remain distinct products; they are not relabelled or silently interchanged.

## C2D2

The joint European analysis uses qualified maize observations from C2D2, version 2.0.0 (Hughes et al., 2023), DOI https://doi.org/10.5281/zenodo.8393135. The archived provider metadata identifies the source licence as CC BY-SA 4.0. The original maize export, provider metadata, protocol documentation and checksums are retained under `data/raw/c2d2/`.

Qualification retains documented planting dates and source development observations, removes repeated regulatory representations, and separates confirmed outdoor trials from unresolved trial settings. Stage observations retain their original reporting meaning and do not become exact stage-onset dates. Source 09 remains distinct from DWD 10. The joint analysis uses ERA5-Land UTC daily temperature aggregates for both data sources; historical AgERA5 inputs remain archived separately.

## Natural Earth

Country boundaries are the public-domain Natural Earth1:50m data. The source notice accompanies the shapefile under research/unified_transfer/assets/naturalearth/NOTICE.md. https://www.naturalearthdata.com/about/terms-of-use/

## Research code and derived outputs

This snapshot provides research code and derived evidence for inspection and reproducibility. No new blanket software licence is assigned here. Third-party dependencies retain their own licences, and this statement adds no restrictions to rights already granted by the original data providers. Contact the repository maintainers for additional permissions concerning original research code.

Published European Environmental Zones: Metzger, M.J. (2018), The Environmental Stratification of Europe, EnS v8, University of Edinburgh, https://doi.org/10.7488/ds/2356, CC BY 4.0. Original data and provenance are retained under `data/raw/europe_en_zones/`; exact weather-cell-center assignments and coverage audits are under `data/other/environmental_zones/`. These zones stratify saved predictions and do not change model fitting.


## SSP climate forcing

NASA NEX-GDDP-CMIP6 supplies daily minimum and maximum air temperatures at 0.25° resolution for the historical experiment, SSP2-4.5 and SSP5-8.5. The five-GCM extraction retains provider asset identifiers, versions, interpolation flags and original daily values in `data/weather/baseline.h5` and `data/weather/ssp.h5`. Original annual payloads and receipts are retained byte-for-byte in `data/other/provenance/weather_consolidation_20261101/source.zip`. The NASA provider and Earth Engine catalogue state that the blanket CC0-1.0 licence supersedes older image-level licence metadata. Attribution: Thrasher et al. (2022), Scientific Data 9, 262, https://doi.org/10.1038/s41597-022-01393-4. Provider documentation: https://developers.google.com/earth-engine/datasets/catalog/NASA_GDDP-CMIP6 and https://www.nccs.nasa.gov/data-collections/nex-gddp-cmip6/.
