# Stage timing, duration and heat exposure implementation plan

> **For agentic workers:** Execute inline with superpowers:executing-plans. Use one independent scientific/code review after verification.

**Goal:** Explain how uncertainty in flowering timing and flowering-to-milk duration propagates into heat-exposure predictions, with new calculations and publication figures.

**Architecture:** Reuse frozen spatial-test windows, recorded-window comparisons and daily Tmax. Integrate exposure under controlled changes in start and duration; split pairwise exposure differences symmetrically into start and duration contributions. Keep observational validation, model disagreement and controlled sensitivity distinct.

**Tech stack:** Existing Python, NumPy, pandas, Matplotlib and publication pipeline.

**Spec:** User requests in this session: heat-exposure-first framing; model structures as tools; timing and duration as mechanisms; shorter Figure 1 labels; DWD/C2D2 complementary coverage; short abstract with its accepted opening two sentences preserved and 0.016 d removed.

## Global constraints

- Preserve all observations, weather, fits and original numerical releases. No new fitting or downloads.
- Use daily Tmax ≥30 °C as primary, 25/35 °C as sensitivities; fractional daily overlap, continuous dates, no clipping or invented endpoints.
- Compare identical eligible sequences; report counterfactual exclusions. Average repeated sequences within observation location before equal-location aggregation.
- Preserve all-five versus four-model sensitivity so linear thermal does not silently determine the conclusion.
- Signed timing and duration contributions must sum exactly to the exposure difference. Absolute contribution magnitudes are not variance shares or probabilities.
- Publication figures: 19 cm width, 300 dpi, 12 pt text, caption, plotting workbook and checked receipt.
- The abstract remains below 250 words; first two sentences stay verbatim. Figure 1 pools observation sources.

## Review focus

- Pairwise model comparisons are dependent; aggregate within sequence/location before uncertainty estimates.
- Counterfactual boundaries can leave the 367-day weather window: exclude explicitly, never clip.
- Arrival proxies/recorded assessments must not become claimed female-silking onsets.
- Contributions can oppose each other; distinguish cancellation and magnitude from net exposure error.
- A controlled perturbation is sensitivity under fixed weather, not a probability distribution or future validation.

## Task 1: Exposure accounting and data checks

Files: create `code/research/earths_future_revision/timing_exposure.py`; tests in `code/tests/test_timing_exposure.py`; evidence in `data/simulation_results/earths_future_revision_20261101/timing_exposure/`.

- [x] Write independent hand-counted tests for fractional exposure, pure timing shifts, pure duration changes, interaction/symmetric attribution, swapped endpoints and invalid windows. Run failing tests before implementation.
- [x] Implement prefix exposure and `decompose_windows(tmax, s0, d0, s1, d1, threshold)` returning total, timing and duration effects.
- [x] Verify one-to-one identities, weather bounds and exact reproduction of archived exposure values; compute all model-pair and recorded-window decompositions, controlled shifts, all-five/four-model comparisons and exclusions.
- [x] Save row-level contributions, aggregate results, examples, source/output hashes and verification. Run tests and independent day-overlap checks.

## Task 2: Mechanism visuals

Files: create `code/research/earths_future_revision/timing_exposure_figures.py`; revise `workflow_figure.py` and `figures.py`.

- [x] Make Figure 1 emphasize stage start, duration, hot-day overlap and exposure uncertainty; keep data/model context compact.
- [x] Render a new numbered results figure with real-weather examples, a controlled sensitivity surface and empirical component contributions. Explain units and support in its workbook/caption.
- [x] Inspect all new/changed images and verify text bounds, collisions, source pooling and numerical bindings.

## Task 3: Integrate the scientific narrative

Files: `manuscript_revision.py`, `delivery.py`, reproduction/evidence verification entry points and active paper outputs.

- [x] Reorder Introduction: heat exposure → stage timing/duration → phenology state of the art and predictive uncertainty → specific objectives.
- [x] Explain DWD temporal coverage (1981–2025) and C2D2 geographic coverage (2002–2021) from retained observations.
- [x] Remove 0.016 d from abstract, select supported substantive results and keep the first two sentences unchanged. Retain full validation evidence in the paper without describing a negligible difference as an important gain.
- [x] Add compact main-text mechanism methods/results; put full accounting and sensitivity details in the supplement.
- [x] Rebuild DOCX/PDF, verify sources and figures, refresh packages/manifests and run relevant tests. Obtain one independent review and fix material defects.

## Working ledger

- No Git repository is present; use additive research files and archived reading copies in outputs instead of worktree/commit helpers.
- Existing abstract is 182 words; first two sentences are accepted. Figure 1 has four panels and is approved in general, but needs less text and greater emphasis on timing/duration.
- Journal question resolved: AGU abstract limit is fewer than 250 words. The user's word-count question concerned the abstract, so do not shorten main Methods solely on that misunderstanding.

## Completed results organization

- Main Results now lead with regional timing/duration exposure effects, followed by one recorded-window agreement section and future exposure.
- Main figures: 1 framework, 2 coverage, 3 timing/duration mechanism, 4 historical exposure, 5 consolidated key-stage/date/duration discrepancies, 6 future exposure.
- Model structures, overall performance, the original MLP-minus-beta operator contrast, site maps, maturity responses and support diagnostics are Figs. S19–S24. Full original diagnostic results and interpretation remain in Sections S21–S23.
- Supplemental navigation and original Discussion prefixes were corrected after independent review.
- Abstract: 180 words; accepted first two sentences preserved; 0.016 d removed. Introduction begins with heat exposure and then connects timing, duration, model state of the art and objectives.
- Verification: full project 316 tests passed; all six main and 24 supplementary figures have verified source-bound workbooks/images and native A4 layout; current DOCX/PDF text and embedded figures match frozen source. Current code/data packages and bundle hashes were checked.
- Additional independent checks: zero-net cancellation, invalid swapped-window rejection and equal-location aggregation with unequal numbers of sequences and model pairs.
- Interpretive limits retained: component magnitudes are conditional accounting, not variance/probability shares; regional ordering is not universal; controlled MDS sensitivity has 19 locations; recorded dates do not prove identical biological onsets.
- Ruling: no Git repository exists, so immutable input releases and local ZIP snapshots protect previous reading copies; no new fitting or external publication.
