# Transformer workflows

Implementation and saved parameters: [`model/transformer/`](../../model/transformer/). Shared observations: `data/phen_ob/site.csv` and `data/phen_ob/phen_ob.csv.gz`; continuous daily forcing: `data/weather/historical.h5`, `baseline.h5` and `ssp.h5`. The unchanged fitted-model cache is inside `historical.h5`. Family identifier: `thermal_transformer`.

| Module | Purpose |
| --- | --- |
| `calibration.py` | Select and refit this model on a random, spatial or temporal split; export fitted weights to its model folder. |
| `validation.py` | Evaluate saved independent test units using MAE and bias in days. |
| `historical.py` | Simulate all seventeen stage dates from historical daily weather. |
| `climate_change.py` | Simulate historical or future seasons from local SSP climate forcing. |
| `sensitivity.py` | Perturb daily temperature and historical climate context with fixed fitted parameters. |

Each module exports `run(...)` and a runnable command-line interface. Calibration retains `calibrate(...)` for array-level fitting; validation retains `validate(...)`. Historical and sensitivity modules export `simulate(...)`; the climate module exports `simulate_year(...)`.

```sh
PYTHONPATH=code:. JOINT_EUROPE_DEVICE=cpu .venv/bin/python -m simulation.transformer.validation --help
```

Full commands, data schemas, split rules, output locations and SSP conventions: [simulation/README.md](../README.md).
