# Linear + MLP Trial Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans; implement this approved experiment inline with one final independent review.

**Goal:** Train and evaluate linear + MLP in the matched four-model design approved by the user.

**Architecture:** New isolated learning, experiment runner and evaluation modules reuse frozen data and unchanged model primitives. Existing paper and fitted bundles are read-only. Source/output SHA256 contracts make training restartable.

**Tech Stack:** Existing Python/NumPy/pandas/PyTorch environment; CPU and existing bootstrap/weather utilities.

**Spec:** docs/superpowers/specs/2026-11-13-linear-mlp-trial-design.md

## Global constraints

- Eleven exact original case memberships and seeds17+fold; temporal fitting weather stops before2011.
- Same MLP architecture, mixed loss and source-only selection/budget policy as beta + MLP; baseline weights frozen.
- Linear teachers/features; source-only normalization; no held-out responses used in fitting or selection.
- All four evaluated on matched finite support; missing remains missing and availability is explicit.
- No manuscript promotion or original-source modification during this trial.

## Review focus

- Excluded-group teacher fitting/tuning must exclude held responses.
- Linear thermal features must be used in training and inference.
- New residuals must not mutate frozen bases or use target normalization.
- Resume must reject changed code, inputs, budget or corrupted files.
- Paired gain interaction and regional/exposure conclusions must retain estimands/support and conditional inference limits.

## Task1: Matched learner

Files: create code/research/earths_future_revision/linear_mlp_learning.py and code/tests/test_linear_mlp_learning.py.
Interface: linear_teachers(cache,dates,visits,joint_weight,steps,seed); residual_data(cache,dates,visits,joint_weight,teacher,response,curvature); fit_bundle(data,train_ids,tune_ids,base,selected_steps,steps=320,seed=17).
- [x] Write tests for correct linear features, teacher exclusion, source-only normalization, frozen base, monotone/missing prediction, and holdout noninterference; run RED.
- [x] Implement using original thermal/MLP/observation/selection primitives; run GREEN and original applicable calibration tests.

## Task2: Restartable eleven-case training

Files: create linear_mlp_trial.py and test_linear_mlp_trial.py.
Interface: run_case(data,case,out,steps=320); run(names=None,out=OUT); CLI.
- [x] Test cache/identity and temporal prefixes with controlled inputs; run RED.
- [x] Implement exact original membership binding, original-base/selection reuse, source hashes, serialization replay and per-case test schedules.
- [x] Train one full case, verify replay/source isolation; train all eleven cases with unchanged settings and log progress.

## Task3: Four-model evaluation

Files: create linear_mlp_evaluation.py and test_linear_mlp_evaluation.py; evidence analysis/.
- [x] Test paired interaction arithmetic, native observation operators, no zero imputation and duplicate-label rejection; run RED.
- [x] Build common-support scores and paired4000 weather-cell bootstrap contrasts; report source/stage and regional effects plus historical exposure using saved windows and identical weather.
- [x] Extend to matched climate application using the new spatial models if inputs/cost permit; retain actual support and fixed management.
- [x] Produce concise reviewable results/figure with numerical source tables; keep active manuscript unchanged.

## Task4: Verification and review

- [x] Run focused and full project tests; name any pre-existing unrelated failures.
- [x] Verify all original inputs/artifacts unchanged and all new hashes/support/identities; independent review of fitting leakage and conclusion support.
- [x] Report observed absolute/relative gains and their interaction, limitations and artifact links. Do not assert the user's hypothesis unless supported.

## Ledger

- Ruling: execution is authorized by “okay try linear + MLP” after the four-model proposal; no second design/plan approval is required.
- Ruling: this is a trial rather than immediate manuscript replacement; train/evaluate first to avoid writing an assumed conclusion.
- Pre-flight: learning produces an artifact with kindMLP and a frozen linear base; runner uses unchanged _predict_artifact; evaluation uses label/u identities, not global FAMILIES dispatch.
- No Git repository; isolate new modules/output rather than mutating prior code or creating a worktree.

## Completion ledger

- Learner RED→GREEN: source-only normalization, linear thermal features, excluded-group teacher noninterference, frozen base, serialization/missingness and held-target noninterference.
- All eleven original cases trained. Frozen linear schedule replay is exact in every case; saved MLP batch replay differs by at most1.53e-5d under the recorded2e-4d tolerance.
- Historical matched supports remain218,901 random,218,728 spatial,80,273 later-year records; historical windows52,669 sequences/4,521locations; climate4,030locations.
- Paired interaction tests RED→GREEN; simultaneous limits are restricted to the three predeclared overall protocols. Secondary source/window estimates use pointwise intervals.
- Final: fixed climate resume forcing/code binding — changed-forcing cache regression RED→GREEN. Strict rebuilt climate exposures are bitwise identical to the preserved first run.
- Final independent scientific/code review: no unresolved Critical/Important finding. Report terminology clarified to native day-scale errors and explicit Tmax threshold.
- Final full suite:381 passed. Original study reproduction verification passes.
- Final minor (documented): individual fit cache signatures omit the imported general runner module; exact original membership hashes/checks mitigate this and the final whole-trial receipt additionally binds its current source.
- Trial report: data/simulation_results/linear_mlp_trial_20261113/report/linear_mlp_results.pdf.
