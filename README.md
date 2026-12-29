# MF-GTNNWR

This repository contains the six-source MF-GTNNWR workflow for estimating annual building operating emissions and evaluating retrofit priorities at a fixed treated floor area.

| Question | Module | Inputs |
| --- | --- | --- |
| How well does the model predict later reports for held-out properties? | `aligned`, `fusion` | Six sources, 157 features and 96 fitting references |
| Which properties account for emissions across the fixed stock? | `inventory`, `application_model` | The same fitted MF-GTNNWR inputs and property-year features |
| How much of the reported total does a fixed-area ranking cover? | `evaluation` | MF-GTNNWR property-level predictions and reports |
| How do income constraints change potential savings? | `allocation` | MF-GTNNWR predictions, floor area, census income and a stated reduction rate |

All study analyses use MF-GTNNWR. The fixed-stock estimator applies the fitted model to the same 3,849-property inventory across 2018–2023. Historical experimental contracts remain in the documentation for provenance and are not part of the current primary analysis.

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

Use tag `v0.2.0` for the six-source MF-GTNNWR implementation. See the
[release notes](RELEASE_NOTES.md) for provenance of earlier contracts.
The code is available under the [MIT licence](LICENSE). The providers' terms apply to
third-party data and pretrained encoders.
