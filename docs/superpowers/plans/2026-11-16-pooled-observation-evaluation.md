# Pooled Observation Evaluation Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans to implement these authorized changes inline.

**Goal:** Remove provider-performance comparisons from the article, supplement, figures and public numerical package, and prevent their regeneration.

**Architecture:** Retain the combined observation cohort and existing fitted models. Restrict evaluation sensitivities to observation/location/region weighting and spatial blocks. Preserve provenance and the actual observation operators.

**Tech stack:** Existing Python/pandas/Matplotlib and Word/PDF publication pipeline.

**Specification:** The user's 16 November instruction requires treating DWD and C2D2 jointly without explaining between-provider performance differences.

## Constraints

- No new model fitting, changed target definitions, or altered primary pooled estimands.
- Preserve regional, seasonal-temperature and dated-event cold-response diagnostics.
- Archive superseded material outside the active publication package.
- Keep the abstract unchanged and newly revised supplementary artwork free of in-image titles.

## Review focus

- No provider-specific performance rows or equal-provider policies in the active evidence or workbooks.
- No provider-performance explanations in prose, captions or cover letter.
- Correct observation operators and provenance remain documented.
- Primary numerical estimates reconcile with the pre-edit snapshot.
- Word, PDF, evidence packages and verification manifests describe the same revision.

## Tasks

- [x] Add a small synthetic regression check proving evaluation remains pooled even when records have different provider identifiers.
- [x] Remove provider evaluation loops and provider-balanced weighting from the active statistical and weather pipelines; regenerate verified evidence from saved predictions.
- [x] Update article/supplement text, robustness figure and regional-support workbook; retain only combined-cohort performance results.
- [x] Rebuild Word/PDF, supplementary data/code archives and manifests.
- [x] Run relevant checks, inspect revised figures and independently verify unchanged primary results and absence of provider comparisons.

## Execution record

- Removed provider-specific phenology, exposure and weather performance outputs and provider-balanced evaluation.
- Archived superseded tables outside the publication bundle. Preserved all 20 retained protected numerical outputs, all pooled weather estimates, fitted models, abstract, table rows, equations and references.
- Built the publication directly from two-model combined-cohort evidence; bypassed the legacy provider-comparison build chain.
- Rebuilt and inspected figures, Word/PDF, numerical workbooks and data/code archives.
- Read-only review identified a remaining phenology loop and an inherited zone-table dependency; both were corrected and covered by regression checks.
- Verification: 426 tests passed; no provider-performance comparison rows remain in the publication data packages.
