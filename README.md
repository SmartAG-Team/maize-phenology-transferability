# Maize phenology across Europe

This branch contains scientific code and [figures with plotting workbooks and captions](paper/figures/) for the European maize phenology study. The figures compare a linear thermal model with a residual correction learned by a multilayer perceptron.

- [Model implementations](model/) define phenological development and stage prediction.
- [Simulation workflows](simulation/) cover calibration, validation, historical simulations, climate scenarios and sensitivity analysis.
- [Observation processing](code/observations/) and [analyses](code/research/) retain the distinction between observed stage dates and growth stage assessments.
- [Data sources](DATA_SOURCES.md) documents the source datasets and attribution.

The study inputs, fitted weights, simulation results and provenance archives referenced by the workflows are stored separately. A checkout of this branch can run the included unit tests. Reproducing the full study requires the corresponding local files under `data/` and `model/*/weights/`.

## Run the unit tests

Use Python 3.12 from the repository root.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest -q
```

For the earlier study, see the [v1.1.0 source and reproduction instructions](https://github.com/SmartAG-Team/maize-phenology-transferability/tree/v1.1.0) and [release assets](https://github.com/SmartAG-Team/maize-phenology-transferability/releases/tag/v1.1.0).
