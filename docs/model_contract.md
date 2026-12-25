# Model contract

The development `model_type()` returns `(torch, Fusion)`. It uses a packed arm
dimension; input tensors follow the original bank implementation.

The fixed-ST identity representation uses96 FIT-reference channels, a shared
2–16–1 GELU distance-modulation network,64–32 GELU context, seven16-dimensional
source tokens and a32–16 query. Spatial distances are divided by4km and year
differences by5. The Gaussian receives the unclipped distance; only the neural
modulation input is clamped to[0,8]. Unavailable scores are masked before a
zero null score is appended and an8-way softmax is evaluated. The null weight
is discarded without renormalizing the remaining seven weights. The identity
representation flattens all seven weighted tokens to112 coordinates.

Context32, content112 and a clipped ridge anchor1 form145 inputs. The local
blocks are145–96 and96–96 with LayerNorm/GELU and a skip around the second
block only. For the fixed-ST configuration gamma=.5; the scalar residual is
bounded by.7tanh. Their sum is bounded by1.5tanh(u/1.5) and added to the
unclipped ridge anchor. The surrounding project converts the resulting log
intensity to tonnes by `area * expm1(clamp(eta,0,25))`, averages seeds in tonne
units, then applies the locked convex ridge blend. This outer wrapper is not
inside `Fusion.forward`.

The application `modules()` function is a separate original A/B implementation.
Do not substitute its heads, checkpoints or application score for the
fixed-ST development score. No project weights are shipped.

Input finite indicators and source availability are distinct from source
completeness. Missing modalities are masked; no seven-source-complete
intersection is imposed. Feature standardization and PCA must use FIT only.
The234-row dictionary lists raw coordinate definitions, not the dimensionality
after finite indicators, coverage context and one-hot expansion in one split.

## No-video development contract

The current candidate in `mf_gtnnwr/no_video_development.py` is a separate
three-channel interface. Its learned media channels are Street-view, Maps
photos and Maps review text. Each channel is projected from 48 input values to
a 16-dimensional token. A 32-dimensional context is formed from standardized
numeric inputs and 24 space–time proximity values. Query attention is masked by
source availability and includes a zero null option. The local block is
81–96–96 with a residual skip, followed by zero-initialized ten-term
coefficient and scalar residual heads. The bounded correction is
`0.25*tanh(shift/0.25)` around the supplied baseline.

The six registered contrasts are `numeric`, `legacy`, `uniform`, `query`,
`shuffled` and `noText`. This branch does not accept a video tensor and does
not silently substitute one. Landsat and other non-media variables remain part
of the qualified numeric/context inputs when the full study pipeline is run.
The public module intentionally omits study-specific loaders and weights, so
the synthetic demo verifies the forward contract but cannot reproduce the
Chicago estimates by itself.
