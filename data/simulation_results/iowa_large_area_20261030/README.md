# Large-area maize phenology diagnostics

The research note evaluates temperature-input dependence and shared prediction errors using the corrected European release `iowa_beta_qc_20261029`. It contains two figures with corresponding Excel plotting workbooks. All numerical results are exploratory and conditional on the archived fitted models.

## Deliverables

- `large_area_research_note.pdf` and `.docx`: scientific narrative, methods, findings and limitations.
- `figures/fig1.png` and `.xlsx`: R6 timing and VT–R6 duration under the two +2 °C input interventions.
- `figures/fig2.png` and `.xlsx`: common timing errors conditional on agreement among six models.
- `temperature_scores.csv`, `window_response_scores.csv`, `window_source_zone_scores.csv`: stage, duration, source and European environmental-zone summaries.
- `agreement_scores.csv`: conditional errors, alternative thresholds and removal of linear thermal from the agreement calculation.
- `temperature_availability.csv`, `temperature_family_availability.csv`: explicit finite-crossing denominators.
- `temperature_support_sensitivity.csv`, `context_support.csv`: climate-range and calendar-year checks.
- `scenarios/*.npz`: all six 17-stage schedules for seven input conditions at every original spatially held-out planting sequence.
- `protocol.json`, `scenario_verification.json`, `analysis_verification.json`, `sensitivity_verification.json`, `verification.json`: analytical design, source fingerprints and verification.

The fixed 1981–2010 mean annual temperature descriptor keeps its original meaning under future daily-weather changes. Perturbing this descriptor is a diagnostic test of the fitted function; it does not establish a physically correct projection or prescribe updating a historical reference normal. Equal-weather-cell estimates describe represented locations, not European cropland area.

The seven scenarios are baseline, daily-temperature perturbations of −2, −1, +1 and +2 °C, reference-MAT-only +2 °C, and simultaneous daily-temperature/reference-MAT +2 °C. Original parameters, sowing dates, DTR, photoperiod and validation memberships are unchanged. Primary scenario comparisons use identical observed records finite under all models at baseline and all three +2 °C interventions. Cooling has separately reported support.

## Reproduction

From the project root, using the existing environment:

```sh
export PYTHONPATH=code:.
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
.venv/bin/python -m research.iowa_beta_qc.large_area
.venv/bin/python -m research.iowa_beta_qc.large_area_checks
.venv/bin/python -m research.iowa_beta_qc.large_area_regions
.venv/bin/python -m research.iowa_beta_qc.large_area_report
.venv/bin/python -m research.iowa_beta_qc.large_area_verify
.venv/bin/python -m pytest -q code/research/iowa_beta_qc/tests/test_large_area.py
```

Existing scenario arrays are reused only when their model, input, membership, code and output hashes agree. The verification checks all 12 primary model bundles, recomputes primary response and agreement estimates independently, verifies identity with the original common-finite spatial cohort, and checks the native 19 cm / 12 pt / 300 dpi figures and their workbooks.

Exploratory pilots of source-climate distance, local offsets and repeated-location bias remain in `outputs/large_area_20261030/`; they did not select models or replace the primary experiment. This research note is a separate analytical extension; the active submitted-format manuscript remains the previous verified revision.
