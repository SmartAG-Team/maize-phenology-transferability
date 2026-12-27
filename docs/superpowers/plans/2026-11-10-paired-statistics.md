# Paired model-choice statistics and concise publication

> **For agentic workers:** Use the independent-domain parallel workflow for numerical modules, then integrate and verify the full delivery.

**Goal:** Add regional inference, paired phenology/exposure skill comparisons and future heat-spread decomposition, and remove low-value repetition from the main article and supplement.

**Architecture:** Three independent analysis modules consume frozen local predictions. A final publication transform selects the reading-copy content and figures while leaving all source evidence and reproducibility outputs intact.

**Tech stack:** Existing Python/pandas/NumPy, Matplotlib, DOCX/PDF rendering.

**Spec:** The preceding recommendation and the user's explicit instruction, “Okay. Try to implement this, and filter out some unimportant results from the main text and the supplementary.” Earlier requirements retain one overall accuracy sentence in the abstract, one overall accuracy main figure, and a model-choice → regional phenology → historical/future exposure narrative.

## Global constraints

- No refitting, new weather, invented stage endpoints or yield response. All inference conditions on saved model fits.
- Preserve identical records within comparisons, sequence-to-location aggregation and native target qualifications.
- Use shared cluster draws across paired outcomes/models; distinguish bootstrap frequencies from posterior probabilities.
- Primary regional contrasts use 95% simultaneous bands for a declared comparison family; direct regional interactions are differences of paired model effects.
- Include neighboring-cell spatial-block sensitivity. Future GCM/phenology partitions describe only the tested finite ensemble and must retain the interaction.
- Main figures retain native 19 cm width, 300 dpi, 12 pt labels and source-bound plotting workbooks.
- Archive reading copies before pruning. Remove redundant results from reading copies, retain complete numerical evidence in the data/code packages.
- Preserve the accepted first two abstract sentences and fewer than 250 words.

## Review focus

- Repeated years and records must not create independent replicates or change equal-location weights.
- Paired accuracy gains require the same recorded windows and source meanings for both axes.
- Degenerate effects, exact ties and small regional support must be reported explicitly.
- Spatial blocks must retain whole weather cells; compare at least two grid origins for a fixed block scale.
- Ensemble composition and geographic support must not change simultaneously in sensitivity claims.
- Pruning must repair figure/section references, equations and first-citation placement in both documents.

## Tasks

- [x] Regional inference: tests first; paired model-minus-beta contrasts, direct region contrasts, shared-bootstrap simultaneous bands and spatial-block sensitivity. New regional main figure and numerical proof.
- [x] Accuracy/exposure: tests first; same-window location-level paired error improvements, quadrant frequencies, regional summaries and a two-panel figure with uncertainty. Numerical proof and methodological limits.
- [x] Future heat spread: tests first; matched GCM × model decomposition, absolute and fractional components, fixed-support ensemble sensitivity; updated future main figure and numerical proof.
- [x] Editorial selection: review every supplementary result; retain only essential target, calibration, transfer, source and support checks. Rewrite main Results around the new evidence and shorten the supplement.
- [x] Integrate, review and deliver: rebuild figures/Word/PDF, inspect changed figures/pages, run project tests and publication/hash/archive checks; refresh packages and manifests.

## Ledger

- No Git repository exists. Backup: `outputs/statistical_revision_20261110/before_statistics.zip`.
- The user accepted implementation of the proposed analyses. This plan records execution choices and does not restart approval.
- The optional Bayesian extension is outside this implementation; the recommended paired and factorial analyses directly address the requested questions.
- Independent analysis modules own separate code, test and output paths; publication integration remains with the parent.

- Numerical domains complete: regional tests5, accuracy/exposure8, future heat15, concise selectors3; full documented CPU/single-thread suite351 passed with5 dependency warnings.
- Unconfigured worker suite runs showed three strict checkpoint precision failures; all three pass in the documented CPU/single-thread environment. No model or checkpoint was changed.
- Regional effect family120; interaction family108;4,000 shared multiplier draws;50/100km blocks at two origins.
- Same-support future result: phenology share20.95%→82.71% when linear is included; expanded-support four-model share19.61% is separately retained.
- Reading selection: main7 figures; supplement24→10 figures and24→12 numbered sections, with equation definitions and all numerical source evidence retained.
- First document build exposed singular-only citation placement for a plural Figs.S4/S5 reference; changed prose to explicit singular references.

- Independent final review reproduced120 regional effects and simultaneous criticals, raw paired gains and quadrant fractions, and all consequential future partitions within9.3e-14. Fixed inference wording: regional interactions compare observed mixtures and do not remove climate/source/stage composition.
- Scientific layout inspected: native figures4/5/7 and supplementary block, composition and accounting pages; all17 numbered figures retain first-citation/caption placement.
- Figure lifecycle fix: future builder retains its proof-bound canonical bundle in heat_partition/publication rather than moving it with the reading-copy temporary stems. Full --paper rebuild passed with17 figure bundles.
- Reference selection now uses the union of preceding main/supplement references and whole-name matches, preserving citations shared across documents while removing unused references.

- COMPLETE: final --verify passed with2822 numerical dependency/output hashes and17 figure bundles. Abstract216 words; first two sentences preserved; main35 pages, supplement50 pages. Main text5082→3939 words, supplement11936→7141 words.
- Final package checks:244 current Python files match code ZIP;18 plotting workbooks match data1; current numerical proofs/publication JSON/pruning manifest and old removed plotting workbooks match/persist in data2; all123 paper bundle hashes pass.
- Final references use29 main and16 supplementary entries, including canonical Romano–Wolf/Yip metadata and retained cross-document source citations.
