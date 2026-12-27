# Linear + MLP: matched four-model trial

This experiment tests the user-approved hypothesis that an MLP correction improves a linear thermal base more than a beta thermal base. It contains newly fitted linear corrections and compares them with the three frozen original model families. The report and figures are in [report/linear_mlp_results.pdf](report/linear_mlp_results.pdf).

All eleven original validation cases were retained: five grouped-random folds, five buffered spatial folds and the pre-2011 temporal calibration. Linear base thresholds are frozen. The MLP uses the same architecture, loss, optimizer, source-only normalization, nested excluded-group teachers and budget-selection policy as beta + MLP, with linear thermal features and linear teachers. Original fitted artifacts and the active manuscript remain separate from this trial.

Primary matched record counts are 218,901 (random), 218,728 (spatial) and 80,273 (later years). Historical prediction-window comparisons retain 52,669 sequences at 4,521 observation locations. All four phenology models in the climate application use exactly 4,030 complete locations across five GCMs, periods, years and thresholds. Missing windows remain missing.

The primary estimand is the difference between linear and beta MLP gains in pooled native day-scale MAE, with paired whole-weather-cell bootstrap intervals conditional on fitted models. Bonferroni intervals cover the three predeclared protocol interactions. Source, stage and heat-window analyses are exploratory; their intervals are pointwise. Window-error summaries weight observation locations equally. Different native target operators and observation compositions remain explicit. Training-seed variability and universal equivalence are not established.

From the complete local repository:

```sh
PYTHONPATH=code:. JOINT_EUROPE_DEVICE=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m research.earths_future_revision.linear_mlp_trial
PYTHONPATH=code:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m research.earths_future_revision.linear_mlp_evaluation
PYTHONPATH=code:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m research.earths_future_revision.linear_mlp_climate
PYTHONPATH=code:. OPENBLAS_NUM_THREADS=1 .venv/bin/python -m research.earths_future_revision.linear_mlp_report
PYTHONPATH=code:. .venv/bin/python outputs/linear_mlp_trial_20261113/verify_delivery.py
```

Each fit has weights, teacher/selection receipts, exact memberships, test schedules and checksums. Analysis/climate proofs bind numerical inputs and outputs. Climate cache signatures additionally verify and bind current forcing before reuse. The whole-trial verification records 381 passing project tests, unchanged original baseline predictions, native figure bundles and the independent record-error replay.

Technical note: per-fit cache signatures bind recorded cases and original membership files, with exact membership comparisons, but omit the imported general runner source. The final whole-trial receipt binds that source separately. Altered split utilities require a fresh reviewed experiment rather than uncritical reuse of this completed trial.
