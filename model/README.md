# Phenological models

The five primary models in the latest paper each have one implementation folder; calibration, validation, historical, SSP climate-change and sensitivity workflows are in the matching `simulation` folder. Additional calendar-duration, expanded-beta and warm-weather experiments are sensitivity controls under `data/simulation_results/earths_future_revision_20261101/calibration/`; their fitted artifacts and group memberships remain separate from these original primary weights.

| Model | Implementation | Calibration | Validation |
| --- | --- | --- | --- |
| Linear thermal (`T`) | [linear_thermal/model.py](linear_thermal/model.py) | [calibration.py](../simulation/linear_thermal/calibration.py) | [validation.py](../simulation/linear_thermal/validation.py) |
| Beta thermal (`nonlinear_T`) | [beta_thermal/model.py](beta_thermal/model.py) | [calibration.py](../simulation/beta_thermal/calibration.py) | [validation.py](../simulation/beta_thermal/validation.py) |
| Random forest (`residual_RF`) | [random_forest/model.py](random_forest/model.py) | [calibration.py](../simulation/random_forest/calibration.py) | [validation.py](../simulation/random_forest/validation.py) |
| MLP (`residual_MLP`) | [mlp/model.py](mlp/model.py) | [calibration.py](../simulation/mlp/calibration.py) | [validation.py](../simulation/mlp/validation.py) |
| Transformer (`thermal_transformer`) | [transformer/model.py](transformer/model.py) | [calibration.py](../simulation/transformer/calibration.py) | [validation.py](../simulation/transformer/validation.py) |

`common/` contains the seventeen-stage schema, causal weather features, cumulative development, observation probabilities and state loading. Both thermal models call `common/schedules.py:predict_thermal` for accumulation and threshold crossings, using their respective temperature responses and fitted thresholds. `api.py` validates and loads fitted artifacts; `prediction.py` dispatches predictions. Fitting optimizers and model-selection routines are confined to `simulation/`.

## Trained weights

Every model folder contains its actual fitted weights, organized as `weights/<experiment>/<validation_case>/weights.pkl`. The adjacent `model.json` identifies the family, stage order, checksum, calibration selection and original fit. Each experiment has an `index.json` listing its available cases. The current paper has eleven cases per model: five random folds, five spatial folds and the 2011 temporal holdout.

- [Random forest weights](random_forest/weights/iowa_beta_qc_20261029/index.json): fitted forests, learning rate and calibrated beta baseline.
- [MLP weights](mlp/weights/iowa_beta_qc_20261029/index.json): network weights, feature normalization and calibrated beta baseline.
- [Transformer weights](transformer/weights/iowa_beta_qc_20261029/index.json): network weights, thermal demands and weather normalization.
- [Linear thermal calibrated parameters](linear_thermal/parameters.json) and [beta thermal calibrated parameters](beta_thermal/parameters.json): readable JSON containing the stage thresholds and response parameters for every published split.

The two thermal models also store their calibrated values directly in `linear_thermal/parameters.json` and `beta_thermal/parameters.json`. Each file contains all eleven fit-specific parameter sets, with thresholds named by stage, curvature, cardinal temperatures, calibration updates and source fingerprints. Thresholds retain their fitted precision. The shared `common/reference_parameters.json` contains fixed settings and initialization values; the model-local files contain the calibrated values.

```python
from model.beta_thermal.model import load_parameters, predict

parameters = load_parameters('spatial_f0_w0.25')
dates = predict(parameters, raw, lengths, context, units, ids)
```

Each checkpoint contains only its own fitted model and reporting link, together with the baseline/preprocessing needed for prediction. It loads without opening the original multi-model bundle. Default test-membership lookup uses the original fit location recorded in its index. The original bundles remain unchanged as provenance. The unreported 2016 fit remains in its original archive.

The stage order is VE, V1–V9, VT and R1–R6. RF and MLP retain the same directly calibrated beta baseline. Linear and beta thermal each use one overall vector of seventeen ordered thresholds within a calibration split. The Transformer architecture and serialized state keys are unchanged. `common/reference_parameters.json` retains the exact fixed cardinal temperatures and threshold-initialization parameters from the original crop-model source.

```python
from model.api import load, predict, stage_at_day

artifact = load('model/beta_thermal/weights/iowa_beta_qc_20261029/spatial_f0_w0.25/model.json')
# raw: [N, H, 3] Tmin, Tmax and daylength; lengths: [N]; context: [N, 5].
# units: aligned unit metadata; ids: requested unit indices.
dates = predict(artifact, raw, lengths, context, units, ids)
```

```sh
PYTHONPATH=code:. JOINT_EUROPE_DEVICE=cpu .venv/bin/python -m model \
  --artifact model/linear_thermal/weights/iowa_beta_qc_20261029/random_f0_w0.25/model.json \
  --data data/simulation_results/iowa_beta_qc_20261029 --output outputs/linear_stage_dates.csv
```

The CLI uses saved independent test membership unless `--all-units` is supplied. Outputs contain stage dates after sowing and calendar dates. Unresolved crossings remain missing. `model.iowa` is a thin compatibility entrypoint to the same current API.

The calibration runner automatically exports model-specific weights for new and verified completed cases. Existing fitted bundles, predictions and observations remain unchanged. Their unused archived entries are ignored by the current five-model interface. Superseded implementations are stored only in the [source provenance archive](../data/other/provenance/source_before_model_simulation_20261101/); they are absent from the active source tree.

All application workflows read prepared inputs from `data/` and load the matching model checkpoint from this directory. See [simulation/README.md](../simulation/README.md) for model-wise commands and output locations.
