# Unreleased — no-video development audit

- Added `no_video_development.py`, a data-independent public core matching the
  December 2026 three-channel development architecture.
- Added a path-independent protocol, aggregate result tables and explicit
  interpretation boundaries under `experiments/no_video_20261216/`.
- Added a 191-row no-video feature dictionary. Historical video definitions
  remain in the 234-row 0.1.2 dictionary for backward compatibility and are not
  part of the candidate main branch.
- Added synthetic forward checks. No original media, addresses, observations,
  labels, fitted weights or credentials were uploaded.

# v0.1.2

- Clarify that vehicle-count dispersion is computed within each 50-frame window.
- Clarify that absolute vehicle-count changes compare adjacent frames, then are averaged across windows/videos.
- Preserve every extraction calculation, feature key, model-function body and numerical result.
- This patch changes metadata descriptions only; no observations, media or weights are added.

# v0.1.1

- Identify the frozen SigLIP2, MiniLM, CLIP, PANNs Cnn14 and YOLO11n extractors.
- Separate extraction model and calculation in the 234-row feature dictionary.
- Specify deterministic text rules, FIT-only PCA, fixed Gaussian projections,
  summer Landsat composites and video-window summaries.
- Preserve the model-function bodies, numerical utilities and initial release.
- Include metadata only; no source observations, media or weights were added.

# v0.1.0

- Publish original development and application architecture functions.
- Add reusable green–purple scientific plotting helpers and a synthetic demo.
- Add 234 individually defined input features with separate metadata columns.
- Include source-function hashes and state the limits of reproduction.
- Exclude private observations, third-party source media, weights and credentials.
