# No-video MF-GTNNWR development record

This directory records the latest qualified development experiments without
uploading property-level observations, addresses, source media, fitted weights,
credentials or platform paths.

## Scope

The main learned media channels are Street-view, Maps-photo and Maps-review
text representations. Numeric property, weather, year, geometry and coverage
inputs remain available to every arm. Video is excluded from this branch. The
full registered experiment uses 30 fixed outer windows and three paired seeds.
The 2018–2023 development panels contain 3,043 non-hospital properties in the
primary B panel and 59 diagnostic properties in H. These are development
panels, not a reserved clean test set.

`protocol.md` is a redacted, path-independent summary of the registered
protocol. `metrics.csv`, `contrasts.csv`, `robustness.csv`, `windows.csv`,
`seed_scores.csv` and `scale.csv` are aggregate outputs copied from the closed
local receipts. They contain no property identifiers.

## Interpretation boundary

The three-channel query-fusion arm improved over the numeric arm within the
first integration branch, but the strong FG reference remained better in that
branch. A later `MFFullDirection` run and the `MFConsensus` run were exploratory
follow-up branches. Consensus applies a fixed external reference correction to
already-fitted outputs and is not a newly fitted end-to-end MF-GTNNWR model.
Its simultaneous intervals cross zero for several key comparisons and its
receipt marks `main_manuscript_changed=false` and
`independent_validation=false`. These files therefore document the experiment
and do not promote it as the final manuscript model.

The public core in `mf_gtnnwr/no_video_development.py` reproduces the no-video
layer order and tensor widths on synthetic arrays. Exact Chicago estimates
require the qualified inputs and frozen weights, which are intentionally not
redistributed.

`code_snapshot/` contains the exact training, replay, scoring and scale scripts
used by the closed local receipts, with SHA256 values in
`code_snapshot/SOURCE_SNAPSHOT.json`. These scripts deliberately retain the
qualified-input boundary and are not advertised as standalone runners. The
path-independent public core and synthetic demo are the runnable part of this
release.
