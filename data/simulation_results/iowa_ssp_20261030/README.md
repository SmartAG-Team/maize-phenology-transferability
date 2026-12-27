# SSP-driven maize phenology projections

Five NEX-GDDP-CMIP6 models supply actual daily minimum and maximum temperatures for SSP2-4.5 and SSP5-8.5 (2041–2060), compared with historical forcing (1995–2014). The ensemble comprises ACCESS-CM2, CNRM-CM6-1, IPSL-CM6A-LR, MIROC6 and MPI-ESM1-2-HR. The downscaled product contains one realization per model. Model-ensemble ranges are not confidence intervals.

The study locations and spatially held-out phenology parameter sets remain fixed. Sowing day is the rounded median of observed planting sequences per ERA5-Land weather cell. The original 1981–2010 MAT and DTR descriptors remain fixed. Native Gregorian weather and astronomical daylength cover 367 days from sowing. For 2014 planting windows only, the subsequent 2015 weather is drawn from SSP2-4.5. Future windows use their respective SSP in 2061. Historical and future years are averaged separately, not treated as paired realizations.

The original daily climate extracts and provider metadata are stored in `data/raw/nex_gddp_cmip6_20261030/`. Files contain the 1,835 native climate cells intersecting the 4,285 study weather-cell centres. Temperatures are in degrees Celsius. Raw reversed Tmin–Tmax pairs remain in these source files; inference orders each pair, preserving its mean. Source dates, interpolation flags, dataset versions and SHA-256 checksums accompany each annual file.

Timing contrasts retain the same locations with finite VT and R6 dates in every year, GCM, scenario and phenology model. Missing arrivals remain missing. `prediction_availability.csv` records finite and same-year arrivals for every stage and all locations; `zone_coverage.csv` reports complete-cohort selection; `same_year_sensitivity.csv` restricts baseline maturity to the sowing calendar year. Full 17-stage schedules remain in `predictions/`. Summaries weight years, locations and GCMs equally. These projections assume fixed sowing and fitted crop parameters and contain no cultivar or management adaptation, direct CO₂ effect or water-stress response.

Offline reproduction from archived inputs (Python environment from the main study):

```sh
PYTHONPATH=code:. python -m research.iowa_beta_qc.ssp_sites
PYTHONPATH=code:. python -m research.iowa_beta_qc.ssp_analysis
PYTHONPATH=code:. python -m research.iowa_beta_qc.ssp_results
PYTHONPATH=code:. python -m research.iowa_beta_qc.ssp_verify
PYTHONPATH=code:. python -m research.iowa_beta_qc.ssp_model_dependence
PYTHONPATH=code:. python -m research.iowa_beta_qc.ssp_figure
```

The `model_dependence/` audit verifies the common beta baseline within RF and MLP and decomposes projected changes using effective model-minus-beta arrival offsets. It retains period-specific arrival means, regional and site-level change contrasts, and temperature-response examples. Descriptive percentiles are distributions of model contrasts, rather than confidence limits. Similar pooled projected changes can reflect offset cancellation and conceal regional differences. These model families share components, so their agreement is not independent evidence of future accuracy.

Optional source reacquisition uses the Earth Engine Python API and an authorized Google Cloud project; authentication credentials are never distributed. The local retrieval command is `PYTHONPATH=code:. python -m research.iowa_beta_qc.ssp_climate --workers 3`. Saved climate inputs support offline inference without provider access.

Source: Thrasher, B., Wang, W., Michaelis, A., Melton, F., Lee, T., Nemani, R., 2022. NASA Global Daily Downscaled Projections, CMIP6. Scientific Data 9, 262. https://doi.org/10.1038/s41597-022-01393-4. Provider documentation: https://developers.google.com/earth-engine/datasets/catalog/NASA_GDDP-CMIP6 and https://www.nccs.nasa.gov/data-collections/nex-gddp-cmip6/.
