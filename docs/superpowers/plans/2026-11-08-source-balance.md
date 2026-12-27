# Source and geographic balance implementation plan

> **For agentic workers:** Use superpowers:executing-plans inline; implementation is authorized by the user's three-step request.

**Goal:** Quantify whether source, geographic and developmental composition changes model comparisons and whether source weighting changes fitted models.

**Architecture:** Preserve all original observations, predictions and fitted models. Add a separate `source_balance` evidence directory, deterministic scoring and common-support definitions, and new uniformly date-scored calibration fits. Integrate supported results with their uncertainty, retaining unfavorable and inconclusive evidence in the archive.

**Tech Stack:** Existing Python environment, NumPy, pandas, PyTorch, existing publication pipeline.

**Spec:** User's 2026-11-08 request and the preceding three recommendations.

## Global constraints

- Both sources use simulated arrival minus recorded date in the new date-based sensitivity; original benchmark operators remain traceable.
- Source masses DWD:C2D2 = 25:75, 50:50, 75:25, fixed before results.
- Fit all five model families in the five original spatial folds and original 2011 temporal split. Preserve source-only tuning, cross-fitted teachers, normalizers and temporal weather prefixes.
- Initial optimization budget 320 with existing calibration-only extension rules. Original curvature grid and fixed cardinal temperatures remain unchanged.
- Evaluation reports record, equal-source, equal-weather-cell, equal-zone/location, and shared-source/stage/zone/year support with explicit exclusions.
- Use 2,000 whole-weather-cell exponential multiplier bootstrap replicates, shared across paired model contrasts; intervals condition on fixed fits.
- No original results or provenance bytes are overwritten. No favorable result is selected by changing weights after inspection.
- New figures use 19 cm width and 12 pt fonts, numbered sequentially, with separate plotting data.

## Review focus

- Missing source-stage-zone support must remain excluded and counted, never replaced with zeros.
- Source masses must survive training, tuning and nested teacher subsetting.
- Original fitting behavior must be unchanged when no source-mass column is present.
- Bootstrap weights must be shared across models and across sources at the same weather cell.
- Reweighted saved-model results must be distinguished from genuinely refitted results.

## Task 1: Evaluation and weighting

- [x] Write and run failing tests for source masses, unsupported strata and paired cluster estimates.
- [x] Implement optional source-mass weights and the source-balance analysis module; preserve changed source bytes in indexed provenance.
- [x] Reconstruct date errors from frozen schedules, join source metadata one-to-one, and compute all prespecified evaluation views and exposure comparisons.
- [x] Verify counts, weighted sums, paired differences and archive integrity independently.

## Task 2: Genuine calibration sensitivity

- [x] Construct identical date targets for both sources without modifying original tables.
- [x] Run restartable source-weight fits for six cases and three source masses; preserve all fit artifacts, selections, source memberships and predictions.
- [x] Verify test exclusion, prefix restrictions, nested teacher exclusion and source-mass receipts; calculate common-support comparisons.

## Task 3: Publication and verification

- [x] Integrate supported, balanced findings into the main text; retain every analysis and fit in supplementary evidence.
- [x] Add distinct supplementary display(s), plotting data and source definitions; rebuild DOCX, PDF and archives.
- [x] Run relevant tests, complete archive verification and an independent review.
