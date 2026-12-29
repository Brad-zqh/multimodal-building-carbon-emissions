# Validation scope

The standard suite exercises synthetic inputs, score definitions, tie handling,
held-out labels, masked permutations, allocation constraints, and compatibility
with the earlier plotting utilities. The CUDA example independently exercises
a forward and backward pass of the six-source model and both application heads,
including the path used for fixed-inventory queries. It checks gradients on
synthetic data without updating parameters.

For this release, local tests additionally compared the model and design
functions to the registered source at the Python syntax-tree level. The scoring,
screening and allocation functions were checked against stored results using
the original local inputs. Those private checks are not part of the public
test suite. No empirical training was repeated to prepare this release.

The hashes in `metadata/aligned_source.json` identify the original scripts
before packaging. `metadata/model_source_pins.json` documents the earlier
architecture definitions. The seven-source feature dictionary belongs to
that earlier model. Use `metadata/six_source_features.csv` for this version.
