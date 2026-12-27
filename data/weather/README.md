# Continuous daily weather

All five phenology models share exactly three active weather files.

| File | Daily coverage | Provider and purpose |
| --- | --- | --- |
| `historical.h5` | 1981-01-01–2026-05-22 | ERA5-Land UTC daily temperatures at all 4,285 retained native cells, linked to 4,530 observation sites. Covers the entire observation period and the continuation of the latest planting windows. |
| `baseline.h5` | 1995-01-01–2015-12-31 | Five NEX-GDDP-CMIP6 GCMs. The analysis baseline is 1995–2014. The 2015 continuation comes from SSP2-4.5 and is explicitly identified in `provider_scenario_by_date`; it is not historical-experiment data. |
| `ssp.h5` | 2041-01-01–2061-12-31 | The same five GCMs under SSP2-4.5 and SSP5-8.5. The analysis period is 2041–2060; 2061 continues planting windows in the same pathway. |

Each date axis is consecutive, including leap days. Every daily temperature in the three stores is finite. `date` is the integer number of UTC calendar days since 1970-01-01. `temperature_C` contains the original Tmin and Tmax channels; `meanT` is their float32 arithmetic mean in °C. Original reversed climate-model extrema are retained; the existing model preprocessing orders them at inference.

Temperature dimensions are `weather_cell × date × extreme` for historical data, `gcm × weather_cell × date × extreme` for the baseline, and `gcm × scenario × weather_cell × date × extreme` for SSP data. The two extreme channels are Tmin and Tmax. The `sites` group contains the shared `site_id`, source, coordinates and `weather_index` linking each site to the corresponding provider cell. Site identifiers are identical to `data/phen_ob/site.csv`. Shared grid cells are stored once rather than copied for each model or observation site.

`historical.h5/frozen_inputs` holds the unchanged raw weather/daylength arrays, lengths and reference context used by the published fitted models. This is one internal cache shared by all models. Its arrays were checked bit-for-bit against the original NPZ. Existing historical temperatures and all 315 original climate-year arrays were also checked exactly. Previously unrequested historical days were acquired from the same ERA5-Land grid without interpolation or replacement of existing finite values.

`data/other/weather_manifest.json` binds the three files to independently verified SHA-256 hashes, dates, dimensions and source comparisons. Readers reject changed or incomplete stores. Provider receipts and historical backfill receipts are included within the files. Original annual payloads, receipts and the superseded shared CSV remain in one checked provenance ZIP at `data/other/provenance/weather_consolidation_20261101/source.zip`.

```python
from simulation.common.weather_store import read_year, store_path

dates, temperatures, cells, original_digest = read_year(store_path('historical'), 2020)
dates, temperatures, cells, original_digest = read_year(
    store_path('ssp'), 2041, gcm='ACCESS-CM2', scenario='ssp585')
```

Current preparation and CSV-export helpers use the dataset-specific daily reader in `simulation/common/weather_store.py`. Copying weather for the current study reuses the shared files. Both `data/weather` and the former climate-directory argument select the verified HDF5 stores; provider retrieval is reserved for explicitly supplied external staging directories. Old NPZ filenames remain as immutable archive identities and for explicit external legacy-input compatibility. An unrelated external dataset never silently uses this study’s weather.

From the repository root, full forcing equivalence and calendar checks can be repeated without extracting the original archive:

```sh
PYTHONPATH=code:. .venv/bin/python -m observations.consolidate_weather --verify
```
