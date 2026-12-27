# Linear versus linear + MLP: Results revision plan

**Goal:** Build the manuscript around whether MLP residual correction of a linear maize phenology model improves held-out heat-exposure estimation across represented European locations, and how the correction changes historical and future exposure estimates.

**Approved scope:** Only linear thermal (`T`) and linear + MLP (`linear_MLP`) in the main text and supplement. Remove beta, beta + MLP, RF and Transformer comparisons, figures, tables, captions and associated conclusions. Preserve original fitted artifacts and prior evidence internally. The user requested this Results plan first; this document does not change the manuscript.

**Evidence:** Verified experiment `data/simulation_results/linear_mlp_trial_20261113/`; eleven matched validation cases, 381 passing project tests, independently reviewed training isolation, exact original linear-base replay and verified climate application. Reuse these fits. New calculations are required for two-model inference, error-gain attribution and selected robustness checks.

**Architecture:** Five Results subsections, ordered from predictive skill to exposure validation, regional explanation and large-scale application. Keep one main figure for phenology accuracy. Retain the study-design and observation-coverage figures, giving seven main figures in total. Reduce the supplement to four focused figures plus essential design, observation and calibration tables.

**Tech stack:** Existing Python/NumPy/pandas/PyTorch analysis, native Matplotlib figure exports and manuscript DOCX/PDF rendering. No new model training is needed for the main comparison.

**Export constraints:** Retain native 19 cm figure width, 300 dpi and 12 pt in-image text. Keep figures and captions together in DOCX/PDF and provide numerical plotting workbooks.

## Scientific framing

Proposed central conclusion:

> MLP residual correction of linear maize phenology reduces held-out flowering-to-milk heat-exposure error by approximately 25% on average, with regional variation and substantial consequences for large-scale exposure projections.

The tested effect is correction versus the same frozen linear base. Historical validation establishes accuracy relative to source-specific recorded flowering-to-milk windows. Future simulations establish the consequences of applying the correction, not future predictive accuracy. Headline averages describe the evaluated location populations, rather than crop-area-weighted continental means.

Suggested manuscript direction: **Residual learning improves heat-exposure estimation for European maize.** Final title wording follows the revised Results.

## 3.1. Residual learning improves held-out phenology predictions

**Purpose:** Establish that the residual correction improves the stage predictions that define exposure windows. Keep this subsection brief: approximately 130–160 words.

**Established results:**

- Spatial pooled native day-scale MAE: **9.52 → 6.72 d**, a **29.5%** reduction.
- Later-year pooled MAE: **9.59 → 6.98 d**, a **27.2%** reduction.
- Grouped random MAE: **9.48 → 6.71 d**, a **29.2%** reduction; show it alongside the other designs, with limited prose.
- Matched scored records: 218,901 random, 218,728 spatial and 80,273 later-year.

**Figure 3:** One compact accuracy figure covering the three validation designs, showing paired model estimates and uncertainty. Preserve source-native dated-event versus assessment scoring qualifications. Put detailed output-specific errors and absolute endpoint-error distributions in the supplement.

**Statistics:** Paired absolute and percentage MAE reductions using shared whole-weather-cell bootstrap draws. Confidence intervals condition on fitted models. Validation populations differ, so their differences do not isolate warming.

**Source:** `analysis/overall_scores.csv`, `analysis/source_scores.csv`, `analysis/stage_scores.csv`, `analysis/common_support.csv`.

## 3.2. Residual correction reduces historical heat-exposure estimation error

**Purpose:** Make exposure validation the principal accuracy result. Approximately 190–230 words.

**Established results at daily Tmax ≥30 °C:**

- Spatial exposure MAE: **1.19 → 0.89 d**, a **25.2%** reduction; paired gain **0.30 d**, pointwise 95% interval **0.23–0.37 d**.
- Later-year exposure MAE: **1.62 → 1.21 d**, a **25.5%** reduction; paired gain **0.41 d**, pointwise 95% interval **0.32–0.51 d**.
- Spatial support: **22,887 recorded windows at 1,978 observation locations**; later-year support: **7,593 windows at 1,193 locations**.
- Benefits are heterogeneous: spatial location-level MAE improves at approximately 53%, worsens at 29% and ties at 18%. Later-year proportions are approximately 51%, 29% and 20%.
- Positive mean gains also occur at 25 and 35 °C. Keep the full threshold comparison in the supplement, including absolute changes alongside percentages.

**Figure 4:** Central exposure-validation figure: paired spatial/later-year MAE and reduction intervals, a diverging map of location-level error changes, and a small improved/worsened/tied summary. Show actual eligible observation locations; do not interpolate an unvalidated continental accuracy surface. Distinguish ties, missing data and unavailable locations.

**Statistics:** Primary inference is the paired exposure-error reduction in spatial and later-year validation. Recompute for exactly the two selected models; report absolute and relative gains with shared weather-cell resampling and an explicitly declared two-comparison family. Sequence errors are averaged within source-specific observation location before equal-location summaries.

**Source:** `analysis/recorded_window_scores.csv`, `analysis/recorded_window_predictions.csv.gz`, `analysis/recorded_window_support.csv`.

**Qualification:** Recorded endpoints retain native biological definitions. The scored reference is not direct measurement of crop injury or female-silking heat stress.

## 3.3. Regional exposure gains reflect corrections to timing and duration

**Purpose:** Explain where gains arise and whether correcting window position or duration contributes more. Approximately 200–250 words.

**Established descriptive shifts on the common historical population:**

- Mediterranean South predicted flowering shifts **52.25 → 73.89 d after sowing**; flowering-to-milk duration changes **14.36 → 22.87 d**.
- Alpine South predicted duration changes **40.85 → 23.58 d**.
- Atlantic Central changes are smaller: flowering **83.81 → 85.40 d**, duration **24.41 → 24.73 d**.

These are simulated changes, not observed accuracy gains. Present the regional paired error gains separately, with source composition and sample sizes. Southern recorded support is small and residual errors remain substantial.

**Required new analysis:** Symmetric fixed-weather attribution of **exposure-error reduction** to flowering-date and duration corrections on recorded windows. Let `L(s,d)=|E(s,d)−E_observed|`. For original `(s0,d0)` and corrected `(s1,d1)`:

- Date contribution: `0.5 × {[L(s0,d0)−L(s1,d0)] + [L(s0,d1)−L(s1,d1)]}`.
- Duration contribution: `0.5 × {[L(s0,d0)−L(s0,d1)] + [L(s1,d0)−L(s1,d1)]}`.
- Their signed sum must equal `L(s0,d0)−L(s1,d1)` exactly.

Calculate contributions per sequence, then aggregate within location and across locations. Require all four actual/counterfactual windows to be positive, finite and inside the same weather horizon; never clip boundaries or impute missing exposure. Report any support reduction and recompute the total gain on that exact attribution cohort. Estimate the paired difference between component contributions before declaring either dominant. These are fixed-weather accounting effects, not proof of physiological causality.

**Figure 5:** Contrasting regional flowering-to-milk timelines, linked to regional date/duration contributions to error reduction. If the attribution has no clear dominant component, show reinforcement and cancellation rather than impose a duration-dominance story.

**Statistics:** Paired regional heat-error gains, with prespecified simultaneous inference for any family of regional significance claims; show support. Treat sparse regions descriptively. Include neighboring-cell block sensitivity and separate source summaries in the supplement. No old 60/54 contrast bands apply to the new comparison.

**Source:** `analysis/historical_unit_windows.csv.gz`, `analysis/historical_location_means.csv`, `analysis/historical_regional_means.csv`, recorded-window predictions and original daily weather.

## 3.4. Corrected phenology changes historical exposure patterns

**Purpose:** Translate the validated correction into its consequences over the larger historical application population. Approximately 140–180 words.

**Established descriptive estimates:**

- Common application support: **52,669 sequences at 4,521 observation locations**.
- Mean ≥30 °C exposure across evaluated locations: **2.22 → 3.31 d**.
- Mediterranean South regional mean: **9.54 → 17.94 d**.

**Figure 6:** Original and corrected exposure maps with a common colour scale, a signed change map and compact regional summaries. Use represented locations or verified application cells; avoid implying crop-area weighting. Keep the distinction between changed simulated exposure and reduced error against recorded windows explicit.

**Statistics:** Equal-location regional estimates and paired model differences. Remove across-model range statistics, model-ranking diagrams and ensemble-membership narratives.

**Source:** Historical unit/location/regional exposure tables from the trial.

## 3.5. Phenology correction materially changes future exposure projections

**Purpose:** Demonstrate the consequence for climate-impact applications. Approximately 170–220 words.

**Established estimates on the same 4,030 complete locations and five GCMs:**

- GCM-forced 1995–2014 ≥30 °C baseline exposure: **3.18 → 4.42 d**.
- SSP5–8.5, 2041–2060 absolute exposure: **5.43 → 8.16 d**, approximately **50% higher** after correction.
- SSP5–8.5 future-minus-baseline increase: **2.25 → 3.74 d**.
- SSP2–4.5 absolute future exposure: **4.97 → 7.37 d**; increase **1.79 → 2.95 d**.

**Figure 7:** Paired baseline-to-future trajectories, GCM-specific changes and a regional change map/panel. Retain both SSPs, common support, fixed sowing/reference climate and complete period definitions. GCM ranges are descriptive ensemble ranges, not confidence intervals.

**Claims:** Describe changed projections and sensitivity to phenology correction. Do not call future estimates more accurate, or declare that uncorrected linear projections underestimate true future exposure.

**Pruning:** Remove phenology-versus-GCM variance-share dominance, leave-model-out comparisons and all beta-family ensemble-composition results. These do not answer the new two-model question.

**Source:** `climate/regional_gcm_responses.csv`, `climate/regional_ensemble_responses.csv`, `climate/site_support.csv`, selected linear/linear_MLP annual schedules and exposure arrays.

## Main figure sequence

| Figure | Role |
|---|---|
| 1 | Two-model residual-learning workflow and validation/application design |
| 2 | Observation coverage and support |
| 3 | Overall phenology accuracy: the only main phenology-performance figure |
| 4 | Historical heat-exposure validation: primary result |
| 5 | Regional timing/duration corrections and exposure-error attribution |
| 6 | Large-scale historical exposure consequences |
| 7 | Future exposure consequences under both SSPs |

## Focused supplementary material

Target four supplementary figures, subject to the new attribution result:

1. **S1 — Robustness of exposure gains:** source-specific native targets, evaluation weighting, support and spatial-block resampling. Separate statistical intervals from observational-definition limitations.
2. **S2 — Endpoint and duration errors:** flowering, milk and duration error distributions by validation design, retaining both improved and worsened outcomes.
3. **S3 — Regional attribution/support:** complete date/duration error-gain contributions, their signed sum, component-difference inference and counterfactual eligibility.
4. **S4 — Threshold/scenario sensitivity:** 25/30/35 °C historical gains and future projections under both SSPs; show absolute values to contextualize relative changes at rare thresholds.

Retain essential source/crosswalk, validation and two-model calibration tables. Update essential equations to describe linear thermal development and the learned residual correction. Remove the beta response equation and obsolete beta-specific diagnostics. Do not reuse the 52.4% assessment-widening attribution, MLP-minus-beta warm-holdout result, beta source-weight refits or expanded-curvature controls as if they described linear + MLP. Recalculate any retained observation-operator diagnostic for this model pair.

## Abstract and Discussion alignment

- Keep **one sentence** on overall phenology accuracy, approximately 27–30% lower MAE across held-out designs.
- Lead abstract Results with approximately **25% lower heat-exposure MAE**, followed by regional variation and the large-scale projection consequence.
- State explicitly that the evaluated exposure is flowering-proxy-to-milk hot-day overlap.
- Discuss why correcting boundary dates/duration changes exposure under the same weather, using the new attribution rather than assuming the mechanism.
- Keep location-level deterioration, source dependence, sparse southern validation, conditional-fit uncertainty and unvalidated future accuracy visible.
- Drop the earlier claim that MLP benefit depends on comparing weak versus strong base formulations: that is no longer the reported study question.
- Do not introduce yield-loss, injury or adaptation-benefit conclusions without corresponding validated outcomes.

## Implementation sequence after this Results plan

- [x] Verify two-model eligibility from the full available records/windows, including any observations previously excluded solely by other models. Keep cohort identities explicit.
- [x] Recompute selected paired scores, regional inference, source/weight robustness and timing-duration error-gain attribution; preserve old fits and source hashes.
- [x] Confirm attribution identities and support before writing mechanism conclusions.
- [x] Rewrite the five Results subsections to approximately 950–1,100 words, then align the abstract, Methods, Discussion, title and conclusions.
- [x] Rebuild seven main and approximately four supplementary figures from two-model workbooks; remove all omitted-model content from active reading copies and data packages.
- [x] Verify numerical claims, source-native operators, statistical families, figure/caption labels, document cross-references and package consistency; obtain one independent scientific review.

## Review focus

- Exposure validation and simulated exposure changes must remain distinguishable.
- Two-model support must be recalculated, not assumed from a four-model filter.
- Error-gain attribution must sum to the paired total on identical eligible windows.
- Location-level worsening and sparse/source-specific support must not be hidden by mean improvement.
- Large-scale applications must not be described as spatially uniform, crop-area-weighted or validated future predictions.

## Execution record — 13 November 2026

The revised manuscript now reports only the frozen linear model and its learned MLP residual correction, with seven main figures and four focused supplementary figures. Results contain 969 words; the abstract contains 189 words and one overall phenology-accuracy sentence.

Reconstructing eligibility independently for the selected pair recovered two historical sequences excluded by the previous comparison. The final historical application cohort is **52,671 sequences at 4,521 locations**, replacing the preliminary 52,669 count above. Climate applications retain 4,030 complete locations and five GCMs.

All recorded windows met the four-window attribution criteria. Mean date/duration contributions to exposure-error reduction are +0.226/+0.074 d spatially and +0.305/+0.109 d in later years. The pooled component contrast supports a larger date contribution; Mediterranean South component dominance remains uncertain. These are fixed-weather accounting effects.

Independent scientific review replayed 300 weather-window integrations, attribution aggregation and climate means. It identified a map-support reporting issue; Figure 4 now distinguishes 360 tied locations from one recorded-window location without eligible paired predictions. No other substantive scientific issues were found in the reviewed scope. Word and PDF equations were corrected and independently checked against the two-model definitions. Final package and full-suite checks are recorded with the delivery.

Final verification: **410 tests passed**. The rendered main article has 31 pages and the supplement 16; all eleven numbered figure/caption pairs stay together at native 19 cm width. All twelve figure bundles, including the graphical abstract, retain 300 dpi and 12 pt image text. Historical/climate evidence passes 143 recorded hash checks; current source-data packages pass the two-model scope audit.
