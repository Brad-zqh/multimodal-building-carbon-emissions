# Six-source analysis

## Annual prediction

One row is a property in a reporting year. A property can include more than one
building. The outcome is annual energy-related greenhouse gas emissions in tonnes
of CO₂ equivalent. The area used inside the model is measured in **thousands of
square feet**. The context and available source features must be prepared before
fitting. Transformations that estimate parameters must use fitting records only.

`aligned.fit_packet(z)` takes a mapping of NumPy arrays. The first `n` rows
are fitting records and the remaining rows are held out. `N` counts both
parts. Start Python with `CUBLAS_WORKSPACE_CONFIG=:4096:8`. For example:

```python
from mf_gtnnwr.packets import validate_packet
from mf_gtnnwr.aligned import fit_packet
import numpy as np

with np.load("prepared_window.npz", allow_pickle=False) as source:
    z = dict(source)
n = validate_packet(z)
fit = fit_packet(z)
predicted_tonnes = fit["pred"][:, 0, :].mean(axis=0)
```

| Field | Shape | Meaning |
| --- | --- | --- |
| `target` | `(n,)` | Fitting labels in tonnes. No validation labels are passed to fitting. |
| `area` | `(N,)` | Strictly positive floor area in thousands of square feet |
| `yr` | `(N,)` | Calendar year. All fitting years precede the held-out year. |
| `xy` | `(N,2)` | Projected horizontal coordinates in kilometres |
| `unit_id` | `(N,)` | Optional property identifiers for overlap detection |
| `ctx` | `(N,28+U)` | Eight numeric fields, twice the fitting-vocabulary use indicators and 20 context fields |
| `refs` | `(96,)` | Indices of distinct fitting rows |
| `eff` | `(N,6)` | Availability after source screening |
| `shuf` | `(6,N)` | Source-specific row permutations within each split part, preserving availability |
| `s0` through `s5` | `(N,w)` | Standardized source blocks in the feature dictionary's order |

The numeric design uses size and age in columns 0–1, heating and cooling
in columns 3–4 and time in column 7 (zero-based). Use the original prepared
feature order for every column. The fitting vocabulary can vary across windows.
An unseen use is represented by zeros. The input widths are 35, 55, 32,
16, 16 and 3 in this order: street views, Google Maps reviews, Google Maps
photos, Flickr images, Flickr text and Landsat. The
[feature dictionary](../metadata/six_source_features.csv) records the columns.
Missing values in the supplied arrays must already have been encoded. A template
is available from `packets.synthetic_packet()`.

Training fits ten variants in a shared batch dimension with separate parameter
slices. The proximity branch modifies Gaussian weights using distances in units of
4 km and year gaps in units of 5 years. A 32-dimensional context queries six
source tokens and itself in four attention heads. Availability masks exclude
unobserved content. The source support multiplier for each use is `count/(count+80)`.
Local adjustments are combined with the reference prediction on the log-intensity
scale before conversion to tonnes. The three seeds are then averaged in tonnes.

The ten axes in `packets.ARMS` are full, coverage, satellite-only, shuffled,
no street, no text, no images, no time, no proximity and no coefficient
correction. The last three variants remove the time gap in proximity, the entire
proximity contribution or the local coefficient term respectively. They do not
delete all time or location information from the numeric predictors.

## Separate inventory estimation

For the stock analysis, `inventory.fit_inventory` accepts a prepared packet,
the number of numeric columns and architecture A or B. The remaining columns
of `X` are 22 coverage fields followed by pairs of value and finite-indicator
blocks for the six sources. The six blocks contain 11, 23, 28, 32, 32 and 3
values respectively, giving 129 values and 129 indicators. The additional
arrays are a ten-row `membership` matrix, a six-column `source_effective`
mask, `area`, `xy_km`, `reference`, `fit_rows` and `y` with held-out outcomes
masked by NaN. The model uses every fourth row of 96 fitting references.
An application query provides `reference_xy_km` for those 24 points.

Fit the A and B candidates on earlier windows. Pass their outputs to
`inventory.choose_architecture` as mappings with `base`, `target`, `A` and
`B`, where A and B are returned network arrays. Average losses across the
earlier validation windows within the same spatial partition. The full
variant determines the architecture. Each variant selects a blend weight
from 0, 0.25, 0.5, 0.75 and 1. For inventory prediction use `states=True`
in the fitted outer model, and pass the resulting weights and ridge terms
to `inventory.inventory_query`. Blending takes place in tonnes. Average the
three seed estimates within each partition and then the three partitions.
Inventory queries and validation forecasts have different purposes.

## Evaluation and allocation

`evaluation.score_windows` reports MAE, RMSE, R², top-decile MAE and recall
for each window and their unweighted means. A property can recur in several
windows. Keep the original row order to resolve boundary ties. For constant
outcomes R² is undefined. `screen_by_area` reports what fraction of observed
emissions falls inside a fixed-area selection. It can hold the area selected
in each use constant and redistribute it proportionally among properties of
that use to separate composition from within-use ranking.

`allocation.retrofit_plans` ranks by intensity, by lower tract income, or by
the mean rank of these two measures. It also reorders properties by intensity
within each income quartile while retaining the third plan’s area in each group.
Quartile labels are supplied at the property level after ranking the eligible
**tracts**. The budget allows a fraction of the last property. Supply consistent
area units. For fixed-list weather comparisons pass the same treated area and
replace the emissions vector in `potential_savings`. Screening coverage,
potential savings and delivered reductions have distinct meanings.

This repository omits data collection, source matching, trained encoder
artifacts, private validation splits, the full suite of comparison estimators
and map layers. It does not reconstruct a private input from synthetic data.
