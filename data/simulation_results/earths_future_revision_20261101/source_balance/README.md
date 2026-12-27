# Source and geographic balance evidence

The original observations, benchmark models and SSP parameters remain unchanged. New date-based sensitivities treat recorded dates identically across DWD and C2D2. All declared source masses and all five model families are retained, including inconclusive or unfavorable comparisons. Source and zone weights define explicit empirical target populations.

Metric reconstruction independently checks the preserved original calibration scores against their saved prediction records; its original fitting cache remains bound to its original code. New source-weight fitting uses separately fingerprinted inputs, code and artifacts.

Reproduce saved-model evaluation: `PYTHONPATH=code:. .venv/bin/python -m research.earths_future_revision.source_balance --part evaluation`.

Resume genuine fitting: `PYTHONPATH=code:. JOINT_EUROPE_DEVICE=mps .venv/bin/python -m research.earths_future_revision.source_balance_fit --workers 2`. CPU is supported by replacing mps with cpu for a new run. Existing artifacts are verified and reused.

Summarize fits: `PYTHONPATH=code:. .venv/bin/python -m research.earths_future_revision.source_balance --part fits`.

Independent checks: `PYTHONPATH=code:. .venv/bin/python -m research.earths_future_revision.source_balance_verify --part all`.

Finalize evidence: `PYTHONPATH=code:. .venv/bin/python -m research.earths_future_revision.source_balance_publication`. The standard paper rebuild then integrates Sections S18–S19 and Figs. S15–S17.
