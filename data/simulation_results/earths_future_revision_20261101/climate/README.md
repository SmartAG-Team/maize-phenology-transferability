# Conditional climate-projection evidence

The original five phenology models, spatially held-out parameters and NEX-GDDP-CMIP6 daily forcing remain unchanged. Historical planting years are 1995–2014; both future pathways use 2041–2060. Period changes average years separately, then compare matched locations; the historical and future years are not paired realizations. Locations and the five GCMs receive equal weight. These summaries describe sampled locations rather than European crop-area totals.

Run from the study root:

```sh
PYTHONPATH=code:. JOINT_EUROPE_DEVICE=cpu .venv/bin/python -m research.earths_future_revision.climate
PYTHONPATH=code:. JOINT_EUROPE_DEVICE=cpu .venv/bin/python -m research.earths_future_revision.climate_beta
```

The first command checks all original prediction hashes and reads the externally verified shared weather stores. Annual exposure intermediates are resumable and checksum protected. The second command applies the calibration-only expanded-curvature variants to each location's original spatially held-out fold, and independently replays the original beta model before calculating the new variants. Expanded variants are response sensitivities, not newly validated preferred models. Neither command trains on climate-projection outcomes.

- `timing_site_support.csv`, `timing_retention_causes.csv.gz`, and `timing_retention_by_zone.csv` preserve full-cohort denominators and location identities. A location is complete only when every required year, period, GCM and specified endpoint is finite.
- `timing_support_sensitivity.csv` distinguishes the original five-model cohort, the expanded four-model cohort, model-specific support and the same-calendar-year restriction. `timing_pairwise_matched.csv` uses explicitly pair-matched locations and periods.
- `timing_factorial_components.csv` partitions the finite GCM-by-phenology matrix's sum of squares into GCM, phenology and interaction components, on the same location set. Full, leave-one-model and shared-beta-group sensitivities are retained. The components are descriptive and do not assume independent phenology models.
- `heat_gcm_responses.csv` and `heat_ensemble_responses.csv` give baseline, future and change in fractional Tmax threshold-exceedance days. Predicted R1–R3 boundaries represent flowering-proxy-to-milk categories; they do not establish female silking. Missing, zero-width and out-of-horizon windows remain unavailable.
- `heat_site_support.csv`, `heat_annual_availability.csv`, `heat_region_ranks.csv`, and `heat_regional_robustness.csv` retain the matched support and the consistency of absolute-exposure and exposure-change rankings. The GCM range is not a confidence interval.
- `season_screen_outcomes.csv` and `season_screen_summary.csv` retain unresolved, before-screen and on/after-screen model outcomes over all locations and years. The endpoint is the earlier of the first Tmin threshold day on/after both sowing and 1 July, and the end of 31 December. Thresholds −2.2°C and 0°C are weather-screening sensitivities. Daily gridded air minima do not resolve tissue temperature or freezing duration and do not validate crop death, injury, or viability.
- `expanded_beta/` preserves two optimization-budget variants, exact original-beta replay checks, matched timing and heat-exposure contrasts, and their source parameter checksum.

`variables.json`, `summary.json`, `verification.json`, and the annual receipts specify units, array axes, source hashes, model dependence and output hashes. Missing arrivals are never imputed, extrapolated, or assigned zero change or exposure. Raw climate inputs and frozen original fitted parameters remain in their original study locations.
