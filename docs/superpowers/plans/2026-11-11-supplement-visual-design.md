# Supplement figure design implementation plan

**Goal:** Make six focused supplementary figures answer distinct scientific questions with suitable visual forms.

**Architecture:** Keep the frozen estimates, resampling, model fits and main figures. Add a presentation module consumed at the end of supplement assembly. Reuse existing summary tables; derive only the descriptive distribution of location-level errors already underlying saved MAEs.

**Tech stack:** Matplotlib, pandas, existing PNG/XLSX/caption/verification exporters and Word/PDF delivery.

**Spec and research:** `docs/superpowers/specs/2026-11-11-supplement-figure-design.md`.

**Design decisions:** Retain S1's forest plot for spatial robustness. S2 uses split violin distributions with original mean/95% intervals. S3 uses MAE–bias planes with marginal intervals. S4 uses a regional contribution matrix with values and original intervals. S5 uses categorical sensitivity profiles. S6 shows threshold trajectories of phenology SS share and absolute ensemble SD. Alternatives rejected: uniform restyling does not fix repeated visual grammar; decorative Sankey/ternary graphics would suggest unsupported causal flows or hide small components.

**Constraints:** Six figures; no new fitting or inferential statistics; preserve all numerical estimates/intervals, source-native targets, distinct cohorts/weights, conditional inference and fixed climate support. Preserve native review format 19 cm / 300 dpi / 12 pt; do not describe it as a journal production specification. Journal research notes distinguish current requirements and access gaps.

## Tasks

- [x] Inspect existing figures, snapshot reading copies and sources, research official journal guidance.
- [x] Implement five graphics in `supplement_visuals.py`; integrate into `supplement_focus.assemble_figures`.
- [x] Check new distribution means against every frozen mean and maintain full intervals in workbooks/captions.
- [x] Inspect all figures and final PDF pages; obtain independent read-only scientific/visual review.
- [x] Rebuild publication, run appropriate existing checks and hash verification, refresh delivery packages.

## Review focus

- Spatial and later-year tests represent different cohorts, never a paired change due to warming.
- A distribution across observation-location means is not a distribution across individual stage records.
- MAE–bias whiskers are marginal intervals, not a joint confidence region.
- Absolute timing/duration accounting components are not additive shares or causal effects.
- Source policies change weights and sometimes support; finite ensemble shares are not total uncertainty probabilities.

## Ledger

- User explicitly authorized implementation and further figure refinement; proceed without an extra design approval round.
- Snapshot: `outputs/supplement_visual_revision_20261111/before_visual_revision.zip`. No Git repository.
- Visual changes are reversible; use existing checks and direct numeric invariance assertions instead of tests that mirror styling.
- COMPLETE: six figures, 19-page PDF (previously18). All six images and captions fit together on their respective pages. Seven main figure images, main abstract and main results text are unchanged.
- Five revised workbooks preserve156 rows of existing displayed values and intervals exactly. Thirty new descriptive-distribution means reproduce frozen scores within2.84e-14. No model fitting or new resampling.
- Forty-five relevant existing tests pass. Full `reproduce.py --paper` and `--verify` pass. All14 active plotting workbooks match data1; current changed code matches codeZIP; location distributions and proof match data2.
- Independent read-only review found no material scientific or visual issue. Optional remaining visual limits: very short S2 mean-CI whiskers against a wide location distribution, and near-overlapping beta/RF points in S3; full-precision intervals remain in the workbooks.
- Final audit: `outputs/supplement_visual_revision_20261111/delivery_verification.json`; overview: `supplementary_figure_overview.png` in that directory.
