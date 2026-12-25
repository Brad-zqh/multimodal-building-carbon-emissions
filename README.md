# MF-GTNNWR

Original multimodal building-carbon model definitions, reusable scientific
figure utilities and a machine-readable feature dictionary.

![Synthetic demonstration, not study observations](docs/synthetic_demo.png)

This release contains the **fixed-spatiotemporal development core**, the
**no-video development core used in the December 2026 experiment**, and the
**frozen-application A/B architecture definitions** as separate modules.
Their function bodies and numerical results must not be interchanged.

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
  historical masked fusion, explicit null option, local coefficients/residual
  and bounded anchor correction. This remains the 0.1.2 interface.
- `mf_gtnnwr/no_video_development.py`: current candidate core with three
  learned media channels, Street-view, Maps photos and Maps review text. Video
  is not an input to this branch. It can be exercised with
  `examples/no_video_demo.py`.
- `mf_gtnnwr/application_model.py`: original A/B application architecture.
- `mf_gtnnwr/figures.py`: annotated scalar heatmaps, concentration curves and
  external-label interval plots; source arrays are never altered for colour balance.
- `mf_gtnnwr/colours.py`: CIELAB-interpolated green–pale–purple mapping and
  empirical/signed value normalizations.
- `metadata/feature_dictionary.csv`: 234 historical input definitions. Extraction model, calculation, source,
  meaning and unit occupy separate columns. The 54 property-use indicators are the union of FIT vocabularies;
  they are not all present in every split.
- `metadata/feature_dictionary_no_video.csv`: 191 definitions after removing
  the historical YouTube/video feature family. This is metadata, not raw data.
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
loads or opening hours. Historical video event scores remain in the 0.1.2
dictionary for backward compatibility, but are excluded from the no-video
candidate. See the dictionary and model contract.

## December 2026 no-video experiment

`experiments/no_video_20261216/` contains the path-independent protocol,
aggregate metrics and robustness summaries for the latest qualified branch.
It excludes property-level records, addresses, raw media and fitted weights.
The later `MFConsensus` files apply a fixed external correction to already
fitted outputs. They are exploratory follow-up analyses, not a newly fitted
end-to-end MF-GTNNWR model. Their receipt records that the main manuscript was
not changed and independent validation was not completed. The tables therefore
document the audit trail and do not promote that follow-up as the final paper
model.

## Version and citation

The tagged 0.1.2 release documents the historical extraction models and
coordinate calculations. The current working tree is the unreleased 0.2.0a1
candidate and adds the no-video development core without replacing the tagged
historical interface. No archival DOI has been assigned in this repository.
Cite the exact commit or tag; do not invent a DOI. The repository does not
claim journal acceptance or that one model dominates all benchmarks.

Code is released under the MIT license. Third-party data and pretrained models
retain their respective providers' terms and are not redistributed here.
