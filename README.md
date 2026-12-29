# MF-GTNNWR

This repository contains the six-source model for estimating annual building
operating emissions, a separate estimator for a fixed property inventory, and
code to compare retrofit priorities at the same treated floor area.

| Question | Module | Inputs |
| --- | --- | --- |
| How well does the model predict later reports for held-out properties? | `aligned`, `fusion` | Six sources, 157 features, 96 fitting references |
| Which properties account for emissions across a fixed stock? | `inventory`, `application_model` | Separate A/B fits, 129 source features plus finite-value indicators |
| How much of the reported total does a fixed-area ranking cover? | `evaluation` | Property-level predictions and reports |
| How do income constraints change potential savings? | `allocation` | A fixed inventory, floor area, census income and a stated reduction rate |

The first two estimators have different inputs and prediction rules. See the
[model guide](docs/six_sources.md) and [validation scope](docs/validation_scope.md).
The original seven-source experiment remains documented under
[earlier versions](docs/model_contract.md). It is separate from the six-source evaluation.

## Run the examples

Use a clean Python environment and run the following commands from the repository root.

```sh
python -m pip install -e .
python examples/compare_plans.py
python -m unittest discover -s tests -v
python examples/make_figures.py --out outputs
```

The examples use synthetic values. The plotting example writes SVG, PDF and PNG files.
For the neural models install a CUDA-enabled build of PyTorch appropriate for your GPU,
then run the following commands.

```sh
python -m pip install -e ".[models]"
python examples/check_cuda.py
```

The CUDA check exercises the model, gradients, masks and inventory query on synthetic
arrays. It does not update weights or fit a study model. Training requires an explicit
call with a prepared fitting and validation packet. See [packet definitions](docs/six_sources.md).

## Data and scope

[Six-source feature definitions](metadata/six_source_features.csv) list the source,
encoding method, calculation, units and input column for each of the 157 predictors.
A semantic similarity score is a model feature, not a measurement of physical equipment,
energy use or opening hours.

The repository provides analysis code and example arrays generated at runtime.
It excludes the original media and text, property records, evaluation packets,
trained weights and credentials. Collection, licensing, record linkage and preparation
of the original platform data are outside this distribution. Reproducing the study
estimates requires the matching prepared inputs, splits and fitted models or refitting
the corresponding configurations. The example output should not be used as evidence
for a city.

## Version and licence

Use tag `v0.2.0` for the six-source implementation. See the
[release notes](RELEASE_NOTES.md) for the scope of earlier versions.
The code is available under the [MIT licence](LICENSE). The providers' terms apply
to third-party data and pretrained encoders.
