# MF-GTNNWR

Original multimodal building-carbon model definitions, reusable scientific
figure utilities and a machine-readable feature dictionary.

![Synthetic demonstration, not study observations](docs/synthetic_demo.png)

This release contains the **fixed-spatiotemporal development core**
and the **frozen-application A/B architecture definitions** as separate modules.
Their function bodies are copied exactly from the registered project sources.
The two architectures and their numerical results must not be interchanged.

## Install and run

```bash
python -m pip install -e .
python examples/make_figures.py --out outputs
python -m unittest discover -s tests -v
```

The example uses explicitly synthetic arrays and writes editable PDF/SVG plus
a PNG preview. It does not reproduce the study's numerical results. To inspect
model classes, install the optional dependency with `pip install -e '.[models]'`.
Training is not launched by importing either module or running the examples.

## Contents

- `mf_gtnnwr/development_model.py`: original shared-distance modulation,
  seven-source masked fusion, explicit null option, local coefficients/residual
  and bounded anchor correction.
- `mf_gtnnwr/application_model.py`: original A/B application architecture.
- `mf_gtnnwr/figures.py`: annotated scalar heatmaps, concentration curves and
  external-label interval plots; source arrays are never altered for colour balance.
- `mf_gtnnwr/colours.py`: CIELAB-interpolated green–pale–purple mapping and
  empirical/signed value normalizations.
- `metadata/feature_dictionary.csv`: 234 input definitions. Extraction model, calculation, source,
  meaning and unit occupy separate columns. The 54 property-use indicators are the union of FIT vocabularies;
  they are not all present in every split.
- `docs/model_contract.md`: tensor dimensions and distinctions between the
  development and application implementations.

## Release scope and data

No original media, addresses, property-level records, fitted weights, protected
evaluation packets or credentials are included. The feature dictionary contains
definitions, not observations. This is a core-code and plotting-method release,
not an end-to-end data/weights release. The study-specific acquisition,
selection and scoring workflows remain outside this release. Reproducing the
paper's empirical estimates additionally requires the corresponding qualified
inputs, frozen configurations and trained weights.

Flickr coordinates are fixed Gaussian projections, not PCA. Google-photo PC
coordinates are FIT-only PCA. Text claim fractions are not measured equipment
loads or opening hours. Video event scores are proxies, not calibrated noise,
traffic flow or energy consumption. See the dictionary and model contract.

## Version and citation

Version 0.1.1 documents the actual frozen extraction models and coordinate
calculations. The architecture functions are unchanged from version 0.1.0. No archival DOI has been assigned in
this repository. Cite the tagged release and its commit; do not invent a DOI.
The release does not claim acceptance by a journal or that one model dominates
all benchmarks.

Code is released under the MIT license. Third-party data and pretrained models
retain their respective providers' terms and are not redistributed here.
