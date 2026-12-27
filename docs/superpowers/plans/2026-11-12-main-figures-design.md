# Main Figures 3–4 design plan

**Goal:** Give the main accuracy and regional-effect figures a clearer visual hierarchy without changing estimates or inference.

**Architecture:** Add `main_result_visuals.py` as a presentation-only layer using frozen overall scores and regional effects/interactions. Invoke it after existing figure assembly; keep numerical analysis modules untouched. Add the explicit Fig.4c–d interaction pointer to the existing Results sentence.

**Design:** Fig.3 uses three aligned, zero-origin MAE lollipop panels above a signed-bias matrix; show all original intervals, directly as whiskers or printed endpoints. Fig.4 uses two regional effect matrices above the already computed Mediterranean South–Atlantic Central interaction intervals. Matrix outlines encode exclusion of zero by the original simultaneous bands; all80 regional estimates and intervals remain in the workbook. Lower panels show all8 selected interactions with their separate108-contrast simultaneous family.

**Alternatives:** Merely restyling the forests retains their repeated structure and compressed nonlinear effects. An eight-panel forest would retain80 intervals but make cross-model regional patterns harder to scan. A map would duplicate geographic context while obscuring interval evidence. The selected matrix-plus-interval design separates pattern and inference.

**Constraints:** Main figures3–4, not S3–S4 (stated assumption after optional clarification). No fitting, resampling, weights or cohort changes. Keep19cm/300dpi/12pt review format, five-model support, source-native qualifications, simultaneous family distinctions and full-precision workbooks. No Git repository; snapshot in `outputs/main_figures_design_20261112/before_redesign.zip`.

## Tasks

- [x] Inspect existing figures, frozen tables, references and assembly; preserve snapshot.
- [x] Implement two new graphics, source-bound selections/proof and final assembly.
- [x] Verify exact score/interval equivalence, region support, zero classification and interaction selection; inspect figures.
- [x] Update the Results panel pointer, rebuild Word/PDF and archives, run appropriate tests and hash checks.
- [x] Obtain independent scientific/visual review and inspect final PDF pages.

## Review focus

- MAE uses an honest zero origin; direct labels must not collide with intervals.
- Bias colour and numbers encode signed bias, not absolute error or model ranking.
- Matrix outlines derive from120-family simultaneous intervals, not pointwise intervals or rounded values.
- The lower interaction panels use a separate108-family band and preserve the ATC reference.
- Every region/model remains displayed; no estimate is removed based on significance or interval width.

## Ledger

- User authorized redesign. Continue implementation without an extra approval round.
- Applicable planning/visualization workflow adapted to publication Matplotlib artifacts and the existing reproduction pipeline.
- COMPLETE: main manuscript remains35pages, with final Figure3 on page19 and Figure4 on page21. Both complete figures/captions fit together; full2244px images are embedded.
- Exact baseline equivalence:30 overall scores/intervals,600 regional effects and540 interactions. All80 displayed regional effects and8 direct interactions retain source values/bands.53 outlines match the original unrounded simultaneous zero-exclusion rule.
- Independent review reproduced regional means from4,521 saved location contrasts (max difference5.33e-15) and direct MDS–ATC subtractions (max difference2.22e-16). Correct120/108 band families remain distinct.
- Review refinements: widen matrix cells and outline interiors so bold negative values fit comfortably; separate MLP and Transformer labels while retaining complete model names and12pt text. Final standalone and embedded-PDF review found no remaining issue.
- All11 other numbered figure images, abstract, supplement text/tables/equations and main Results numbers remain unchanged. Main Results only add the Fig.4c–d panel pointer.
-49 existing regression checks pass; full `--paper`, final refined document/archive rebuild and `--verify` pass.14 current plotting workbooks, new source-bound selections/proof and current changed code match their delivery archives.
- Final audit: `outputs/main_figures_design_20261112/delivery_verification.json`; `audit_delivery.py` reproduces the comparison against the immutable snapshot.
