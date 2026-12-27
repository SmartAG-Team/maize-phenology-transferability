# MAE at archived observation locations

The analysis pools 218,728 spatially held-out observations at 4,530 source-specific mapped locations (2,232 DWD and 2,298 C2D2). Locations group records by source and latitude/longitude rounded to six decimals. DWD coordinates are the packaged mapped observation coordinates; C2D2 coordinates are reported EEA 10-km grid centres. These are the coordinates available in the observation archive, not field GPS. Coincident records pool within source, retaining the number of original site identifiers.

Each model uses identical observations at a location. MAE averages absolute temporal error across available stages and years. DWD errors compare arrival dates; C2D2 errors compare assessment dates with simulated stage intervals. Local errors do not standardize stage composition across locations. Equal-location summaries and minimum-support sensitivities are descriptive, rather than site-specific confidence limits.

`site_scores.csv` retains each location's MAE, bias and support for all five models. `location_contrasts.csv` retains the paired MLP-minus-beta differences; `support_sensitivity.csv` tests minimum counts of 1, 5, 10 and 20. `pooled_reconstruction.csv` independently verifies agreement with the original observation-weighted overall MAEs. `verification.json` binds all source and output hashes.

Figure 6 uses common 0–30 d MAE and ±3 d difference scales with saturated tails explicitly marked. Full values remain in the plotting workbook and CSVs. Model parameters and observations are unchanged.
