# Model choice in the abstract and Results

> **For agentic workers:** Execute in this session with evidence checks for each task.

**Goal:** Report the scientific consequences of phenology model choice for accuracy, regional flowering dates and duration, historical heat exposure and climate-change exposure.

**Architecture:** Reuse the five frozen spatial-test schedules and existing SSP simulations. Add descriptive summaries of identical historical sequences, promote the overall accuracy figure, and keep detailed diagnostics supplementary.

**Tech stack:** Existing Python, pandas, Matplotlib and DOCX/PDF publication pipeline.

**Spec:** The three user instructions in this session: one overall accuracy sentence in the abstract and one corresponding main figure; organize abstract/Results around model choice, regional differences, baseline/future exposure, and yield if evidence permits; prioritize results of scientific value.

## Global constraints

- Preserve observations, forcing, fits and original numerical evidence; no new training or downloads.
- Distinguish errors from between-model disagreement, regional means from mean within-sequence ranges, and historical ERA5 exposure from the GCM baseline.
- Aggregate sequences within location before equal-location regional means. Retain all-five and without-linear comparisons on identical support.
- Keep the accepted first two abstract sentences and fewer than 250 words.
- Native figures retain 19 cm width, 300 dpi, 12 pt text, captions, plotting workbooks and verification receipts.
- Yield is an implication only: no matched yield observations or validated yield simulator were found.

## Review focus

- Unequal numbers of sequences must not change location weights.
- Reject incomplete model panels, duplicate rows and invalid windows.
- Do not substitute a range of regional means for a mean of sequence ranges.
- Update first-citation figure ordering and all cross-document references.
- Keep scientific claims and generated reading copies bound to the same numerical sources.

## Tasks

- [x] Add and run failing aggregation tests using hand-calculated unequal-location examples; implement matched-support summaries and independently check against existing exposure tables.
- [x] Create the regional flowering/duration figure; inspect its native-size output.
- [x] Revise abstract, Results, discussion implications, figure mapping and delivery metadata. Promote overall accuracy; retain recorded-window diagnostics in the supplement.
- [x] Rebuild DOCX/PDF and data/code packages; run publication/evidence verification and relevant tests; inspect the changed manuscript pages.

## Ledger

- No Git repository is present. Previous reading copies and affected sources are protected by `outputs/model_choice_revision_20261110/before_model_choice.zip`.
- The user's explicit revision request authorizes implementation. Proceed directly with the existing publication format.

- Numerical aggregation: 4 new tests passed after observed failures; replayed published exposure/duration means within 1e-10. Full suite: 320 passed, 5 existing dependency warnings.
- First rebuild passed: 31 numbered figures, all source/figure checks, current data/code packages. PDF inspection found and corrected stale section-based front matter and one SSP2-4.5 rounding value (3.01 d).
- Figure 4 inspected at native export and on manuscript page; all labels and captions remain legible.

- COMPLETE: final 212-word abstract, seven main and 24 supplementary figures; Word/PDF and companion front matter synchronized. Final reproduction verification passed, with 2777 numerical dependency/output hashes checked.
- Independent review reproduced all regional means and sequence ranges within 1.5e-14 d and found no unresolved material defects.
- Final packaging checks passed: 235 current Python sources in code archive, 32 matching plotting workbooks, current publication/evidence files in data archive, and all 179 paper-bundle hashes.
