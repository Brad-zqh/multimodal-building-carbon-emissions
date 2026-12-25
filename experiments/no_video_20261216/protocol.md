# Registered no-video protocol (path-independent summary)

- Target: annual property-level operational energy-related CO2e.
- Media channels: Street-view, Maps photos and Maps review text. No video
  channel is present in the main branch.
- Context: standardized property, weather, year, geometry and source-coverage
  inputs, plus 24 training-referenced space–time basis values.
- Fusion: 48-dimensional source representations, 16-dimensional source tokens,
  masked null-aware attention, 32-dimensional context, a 96–96 residual MLP,
  zero-initialized coefficient and residual heads, and a bounded 0.25 correction
  around the FG baseline.
- Contrasts: numeric, legacy, uniform, query, shuffled-content and no-text.
- Windows and seeds: 30 fixed outer windows and seeds 42, 123 and 2026. Epochs,
  optimizer, batch size, normalization and block resampling are fixed in the
  local registration receipts.
- Evaluation: property-equal MAE, RMSE, R2, intensity MAE and bias, with 5-km
  primary blocks and 2.5-km/10-km sensitivities. All windows and seeds are
  retained. No outer outcome is used to select a model.
- Data boundary: no addresses, property identifiers, raw media, labels or fitted
  weights are included in this repository.
