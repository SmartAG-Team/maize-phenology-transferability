# Shared study data

All models use the same observation tables and continuous daily weather files.

| Resource | Contents |
| --- | --- |
| [phen_ob/site.csv](phen_ob/site.csv) | `site_id`, `source`, `lat`, `lon`; 4,530 source-specific observation locations with WGS84 coordinates. |
| [phen_ob/phen_ob.csv.gz](phen_ob/phen_ob.csv.gz) | `observation_id`, `site_id`, `sequence_id`, `year`, `planting_date`, `date`, `stage`, `observation_type`; 220,281 qualified phenology observations. |
| [weather/](weather/README.md) | Exactly three continuous daily files: `historical.h5`, `baseline.h5`, `ssp.h5`. Shared site links, Tmin, Tmax, daily mean temperature, calendars and provider provenance. |

`site_id` is stable for each source and observation-coordinate pair. `sequence_id` preserves distinct planting sequences at the same site. `observation_type` distinguishes `stage_arrival_date` from `growth_stage_assessment`. Observation dates use ISO `YYYY-MM-DD`; `year` denotes the planting season.

Historical forcing is complete at all 4,285 retained weather cells from 1981-01-01 to 2026-05-22, corresponding to 75,098,340 logical site–date records. Provider cells are stored once and linked to the shared site table. The baseline contains five GCMs for 1995–2014 with an explicitly identified 2015 SSP2-4.5 continuation. The SSP file contains both pathways for 2041–2060 with 2061 continuation. Temperature units are °C. Leap days and consecutive daily calendars are retained.

## Five folders

- `phen_ob/`: the two shared tables, extended source observations and frozen calibration metadata.
- `weather/`: the three shared daily weather files and their schema guide.
- `raw/`: original provider inputs such as C2D2 and environmental zones; original annual climate files are preserved in the consolidated provenance archive.
- `simulation_results/`: current calibration, validation and numerical analyses supporting the paper.
- `other/`: input checksums, environmental-zone geometry, literature and indexed provenance archives.

`other/shared_data_manifest.json` records observation/weather bindings; `other/weather_manifest.json` records the independent weather hashes and full source-equivalence checks. The original fitted-model weather/daylength/context cache remains unchanged within `weather/historical.h5`. All model-wise commands use these common readers; no model-specific weather copies are created.

```sh
PYTHONPATH=code:. .venv/bin/python -m simulation.common.shared_data
```

Original annual weather payloads and receipts are retained byte-for-byte in `other/provenance/weather_consolidation_20261101/source.zip`. Other superseded experiments remain in `other/provenance/legacy_data_20261101/`. Their original paths and hashes can be verified with `simulation.provenance.verify_recorded_hash` without restoring scattered working files. The active manuscript is stored only in `../paper/`.
