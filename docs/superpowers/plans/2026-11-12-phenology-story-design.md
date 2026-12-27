# Scientific figure narrative implementation plan

**Goal:** Implement the approved journal-inspired direction in main Figures3,4,6: distribution and precise accuracy summaries, biological development timelines, and the overlap of actual model windows with hot weather.

**Architecture:** Separate descriptive selection/validation (`story_evidence.py`) from graphics (`story_figures.py`). Final presentation replaces main_result_visuals exports and retains frozen statistical tables. Add a source-bound descriptive proof to existing delivery/verification domains.

**Design:** Fig3 has empirical absolute-error distributions for three validation designs above the original MAE/bias interval summaries. Fig4 shows ATC/MDS mean flowering-to-milk timelines, a geographic locator and the existing MDS–ATC interaction intervals. Fig6 combines actual daily weather and five saved windows for a previously fixed example with the full historical population map and all-region exposure means.

**Constraints:** No fitting, new observations, resampling or changed primary estimates.19cm/300dpi/12pt review format; seven main and six supplementary figures. Preserve source-native observation operators, equal-record versus equal-location weights and distinct cohorts. A mean regional window is descriptive and never integrated over mean weather. The weather example is illustrative, not a population estimate, observation-error comparison or yield result. The existing declared120/108 simultaneous families remain intact in workbooks.

**Scientific selections:** Reproduce30 pooled scores from original common-finite record errors; retain ECDF zero mass and tails. Show the pre-existing focal ATC/MDS contrast. Reuse the published-in-archive example selected near median recorded exposure/duration without choosing on disagreement; use actual saved model windows and independently replay fractional hot-day overlap.

## Tasks

- [x] Preserve current sources/reading copies: `outputs/phenology_story_design_20261112/before_story.zip`.
- [x] Implement descriptive evidence selectors and meaningful ECDF/fractional-overlap checks.
- [x] Draw Figures3,4,6 with labels, scope and uncertainty intact.
- [x] Repair panel references/captions; rebuild source-bound workbooks, Word/PDF and archives.
- [x] Run numerical invariance and relevant regression checks; inspect final figures/PDF and obtain independent review.

## Review focus

- Native assessment-compatible zeroes are not exact onset predictions.
- ECDF rank thinning must preserve zero mass/endpoints and have bounded vertical approximation error.
- Regional timelines are mean endpoints/durations, not individual plants or confidence bands.
- Case selection must not depend on between-model differences; hot segments use actual daily threshold/fractional overlap.
- Population range maps and regional mean ranges represent different summaries and must be labelled distinctly.

## Ledger

- User explicitly requested implementation after reviewing the design recommendations; no further approval needed.
- No Git repository. Existing fitted/numerical analysis modules stay untouched; extend presentation and verification only.
- COMPLETE: new Figures3/4/6 are embedded on manuscript pages19/21/25. Main PDF remains35pages and supplement19pages, with7main/6supplementary figures. All complete captions fit with their figures.
- Exact baseline invariance:30 displayed score/interval rows,72 source scores,600 effects,540 interactions,8 direct contrasts,4,521 map rows,50 regional means,5 overall means and320 availability rows. Ten other numbered figure PNGs are byte-identical.
- Replayed all30 scores from original records (max difference8.88e-15). ECDF zero masses/maxima retained; maximum vertical approximation below0.084percentage points. Independently replayed all5 actual-case exposures using fractional daily overlap. Ten regional mean windows match frozen endpoints/durations.
- Abstract and all result numbers unchanged. Main text only updates Fig3d and Fig6c–d panel pointers. Supplement text, tables and equation mathematics unchanged.
-55 relevant tests pass (including6 meaningful new distribution/fractional-overlap tests). Full --paper, final refined rendering/archive rebuild, --verify and archive audits pass.14workbooks and current code/tests/selections match delivery archives.
- Independent scientific/visual review found no material issue. Final refinement defines the bias sign explicitly and improves Fig6 longitude-tick/colorbar clearance. Final embedded-PDF review passed without remaining issues.
- Audit: `outputs/phenology_story_design_20261112/delivery_verification.json`; `audit_delivery.py` reproduces comparisons against the immutable snapshot.
