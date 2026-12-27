# Three-model study implementation plan

**Goal:** Report only linear thermal, beta thermal and beta + MLP throughout the article, supplement and active numerical/figure delivery.

**Authorization:** User explicitly selected these three models and requested removal of the other models from both main text and supplementary. Do not retain omitted-model benchmark narratives or comparisons. Preserve immutable prior inputs internally; do not refit any model.

**Architecture:** New selected-model evidence under `three_model_revision/{historical,climate}`. Dedicated three-model publication transform and final figure builders consume that evidence. Historical point predictions and overall common-record support are unchanged; recompute all model-set-dependent ranges, accounting means, simultaneous bands and future factorial components. Current delivery packages expose the selected-model release; prior five-model reports stay outside active reading copies.

**Configuration:** `three_model_config.py`: FAMILIES=(T,nonlinear_T,residual_MLP), BETA_PAIR=(nonlinear_T,residual_MLP), COMPARATORS=(T,residual_MLP). Display names Linear thermal, Beta thermal, Beta + MLP.

**Evidence interfaces:** `three_model_statistics.prepare()` writes historical CSVs/verification under OUT/historical, including regional_effects,regional_interactions,regional_means,regional_spread,location_model_ranges,unit_exposures,contribution_summary,overall_scores and selected original score tables. Regional families are60 effects and54 interactions. `three_model_climate.prepare()` writes selected climate arrays/support, regional_gcm_responses,regional_ensemble_responses,factorial_components and summary/verification under OUT/climate; roles three_models and beta_pair use identical4,030 locations. `three_model_content.integrate(article,supplement)` rewrites model scope and every model-dependent result from these tables while keeping7main/6supplement figures. Root owns final figures/integration/packages; independent historical, climate and content tasks have disjoint source files.

## Tasks

- [x] Snapshot sources/reading copies: outputs/three_model_revision_20261112/before_three_models.zip.
- [x] Verify unchanged equal-record common support and4,030-site climate support for the selected models.
- [x] Recalculate regional60/54 simultaneous families and three-model historical ranges/accounting.
- [x] Recalculate three-model/beta-pair future responses, hotspot counts and factorial shares on identical support.
- [x] Replace all article/supplement model descriptions, parameters, result numbers, captions and plot content.
- [x] Rebuild all active figures/workbooks, documents and selected-model numerical/code packages.
- [x] Check model exclusion, numerical identities, cross-references, final PDFs and independent scientific review.

## Review focus

- No nominal-winner claim based on marginal accuracy differences.
- Membership-dependent statistics must be recalculated; never relabel old four/five-model shares.
- All CI families and accounting pair counts agree with selected models.
- Equal-record and equal-location estimands, native criteria and fixed-support assumptions remain explicit.
- No omitted model names, predictions, rows or legends in active article, supplement or plotting workbooks.

## Ledger

- No Git repository; original fitted predictions and legacy evidence remain immutable.
- Study scope is the comparison of a linear temperature response, nonlinear beta response and learned correction to beta. The reduced scope does not establish universal superiority or independent-model ensemble probabilities.

## Final verification

- 47 focused statistical/evidence tests passed.
- 2,967 numerical source/output hashes verified on final evidence.
- All 13 numbered figure bundles plus graphical abstract checked for selected-only content; native 19 cm/300 dpi and 12 pt labels retained.
- All 8 supplementary equations preserved and editable; figures/captions stay together and cross-references resolve.
- Independent review replayed regional means/bands and future SS/SD identities; corrections to evaluation-policy wording, figure panels and explicit support labels implemented.
- Three broader legacy checkpoint replays retain tiny floating-point differences against 1e-10 tolerance; preserved archived predictions used here are unchanged. No refitting or checkpoint alteration performed.
