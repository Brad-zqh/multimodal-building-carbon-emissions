"""No-video development core for the MF-GTNNWR experiment.

This module is the public, data-independent form of the December 2026
development branch.  It keeps the registered layer order and tensor widths,
while leaving data loading, feature extraction, training windows and fitted
weights outside the release.  The main learned media channels are
Street-view, Maps-photo and Maps-review-text representations.  Video is not an
input to this branch.

The module is intentionally small enough to run on synthetic arrays.  It does
not claim to reproduce the Chicago estimates without the qualified inputs and
the frozen run manifest described in ``experiments/no_video_20261216``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence


@dataclass(frozen=True)
class NoVideoConfig:
    """Tensor widths used by the registered no-video development branch."""

    source_channels: int = 3
    source_width: int = 48
    token_width: int = 16
    context_width: int = 32
    hidden_width: int = 96
    query_width: int = 16
    coefficient_terms: int = 10
    proximity_width: int = 24
    final_cap: float = 0.25


ARM_NAMES = ("numeric", "legacy", "uniform", "query", "shuffled", "noText")


def _torch():
    try:
        import torch
        from torch import nn
        from torch.nn import functional as F
    except ImportError as exc:  # pragma: no cover - exercised when torch is absent
        raise ImportError(
            "NoVideoFusion requires the optional 'models' dependency. "
            "Install with `pip install -e '.[models]'`."
        ) from exc
    return torch, nn, F


def _bank_linear(torch, nn, arms: int, in_width: int, out_width: int, *, seed: int, zero: bool = False):
    """Create the per-arm affine layer used by the registered model."""

    class BankLinear(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.empty(arms, in_width, out_width))
            self.bias = nn.Parameter(torch.zeros(arms, 1, out_width))
            if zero:
                nn.init.zeros_(self.weight)
            else:
                generator = torch.Generator().manual_seed(seed)
                bound = (3.0 / max(in_width, 1)) ** 0.5
                nn.init.uniform_(self.weight, -bound, bound, generator=generator)

        def forward(self, x):
            return torch.bmm(x, self.weight) + self.bias

    return BankLinear()


def _expand_arm_tensor(x, arms: int, torch):
    """Return ``x`` as ``[arms, observations, width]`` without copying."""

    if x.ndim == 2:
        return x.unsqueeze(0).expand(arms, -1, -1)
    if x.ndim == 3 and x.shape[0] == arms:
        return x
    raise ValueError(f"expected [n,width] or [arms,n,width], got {tuple(x.shape)}")


def build_no_video_model(
    arms: int = 6,
    *,
    arm_names: Sequence[str] = ARM_NAMES,
    numeric_width: int,
    seed: int = 2026,
    config: NoVideoConfig | None = None,
):
    """Return ``(torch, model)`` for the no-video development architecture.

    ``numeric_width`` is the width of the standardized numeric/context block.
    ``arm_names`` controls the six registered contrasts.  The returned class
    accepts shared or arm-packed source arrays and performs no data I/O.
    """

    torch, nn, F = _torch()
    cfg = config or NoVideoConfig()
    if arms != len(arm_names):
        raise ValueError("arms must equal the number of arm names")
    unknown = set(arm_names) - set(ARM_NAMES)
    if unknown:
        raise ValueError(f"unknown arm names: {sorted(unknown)}")
    kinds = torch.tensor([ARM_NAMES.index(name) for name in arm_names], dtype=torch.long)

    class Norm(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(arms, 1, cfg.hidden_width))
            self.bias = nn.Parameter(torch.zeros(arms, 1, cfg.hidden_width))

        def forward(self, x):
            return F.layer_norm(x, (cfg.hidden_width,)) * self.weight + self.bias

    class NoVideoFusion(nn.Module):
        """Spatially conditioned masked fusion with no video channel."""

        def __init__(self):
            super().__init__()
            self.config = cfg
            self.register_buffer("arm_kind", kinds)
            self.context = nn.Sequential(
                _bank_linear(torch, nn, arms, numeric_width + cfg.proximity_width, 64, seed=seed + 11),
                nn.GELU(),
                _bank_linear(torch, nn, arms, 64, cfg.context_width, seed=seed + 13),
                nn.GELU(),
            )
            self.source_encoders = nn.ModuleList(
                [_bank_linear(torch, nn, arms, cfg.source_width, cfg.token_width, seed=seed + 31 + j)
                 for j in range(cfg.source_channels)]
            )
            self.query = _bank_linear(torch, nn, arms, cfg.context_width, cfg.query_width, seed=seed + 17)
            self.first = nn.Sequential(
                _bank_linear(torch, nn, arms, cfg.context_width + cfg.source_channels * cfg.token_width + 1, cfg.hidden_width, seed=seed + 19),
                Norm(),
                nn.GELU(),
            )
            self.second = nn.Sequential(
                _bank_linear(torch, nn, arms, cfg.hidden_width, cfg.hidden_width, seed=seed + 23),
                Norm(),
                nn.GELU(),
            )
            self.coefficient = _bank_linear(torch, nn, arms, cfg.hidden_width, cfg.coefficient_terms, seed=seed + 29, zero=True)
            self.residual = _bank_linear(torch, nn, arms, cfg.hidden_width, 1, seed=seed + 37, zero=True)

        def forward(
            self,
            numeric,
            sources: Iterable,
            mask,
            baseline,
            distance,
            time_lag,
            *,
            permutation=None,
            legacy_sources: Iterable | None = None,
        ):
            """Predict log intensity and return attention weights.

            Inputs use ``[n,width]`` or ``[arms,n,width]`` tensors.  ``sources``
            contains Street-view, Maps-photo and Maps-review-text arrays in
            that order.  ``mask`` is ``[n,3]`` or ``[arms,n,3]``.  ``baseline``
            is log intensity.  ``distance`` and ``time_lag`` are standardized
            non-negative proximity coordinates.  ``permutation`` is optional
            and is used only by the registered shuffled-content contrast.
            """

            if len(tuple(sources)) != cfg.source_channels:
                raise ValueError("sources must contain Street-view, Maps-photo and Maps-review-text")
            # Materialise the iterable once because the model uses it twice.
            sources = tuple(sources)
            legacy_sources = tuple(legacy_sources) if legacy_sources is not None else sources
            x = _expand_arm_tensor(numeric, arms, torch)
            n = x.shape[1]
            mask = _expand_arm_tensor(mask, arms, torch).bool()
            base = _expand_arm_tensor(baseline, arms, torch).squeeze(-1)
            dist = _expand_arm_tensor(distance, arms, torch)
            lag = _expand_arm_tensor(time_lag, arms, torch)
            if dist.shape[-1] != 1 or lag.shape[-1] != 1:
                raise ValueError("distance and time_lag must have width 1")
            if permutation is None:
                permutation = torch.arange(n, device=x.device).expand(arms, -1)
            if permutation.shape != (arms, n):
                raise ValueError("permutation must have shape [arms,n]")

            # The registered branch learns a two-coordinate spatial/time
            # modulation and applies a fixed Gaussian proximity kernel.
            proximity = torch.exp(-0.5 * (dist + lag))
            context = self.context(torch.cat((x, proximity.expand(-1, -1, cfg.proximity_width)), dim=-1))

            tokens = []
            for j, encoder in enumerate(self.source_encoders):
                value = _expand_arm_tensor(sources[j], arms, torch)
                legacy = _expand_arm_tensor(legacy_sources[j], arms, torch)
                shuffled = torch.gather(value, 1, permutation.unsqueeze(-1).expand(-1, -1, value.shape[-1]))
                kind = self.arm_kind[:, None, None]
                value = torch.where(kind == 1, legacy, value)
                value = torch.where(kind == 4, shuffled, value)
                value = torch.where((kind == 0), torch.zeros_like(value), value)
                value = torch.where((kind == 5) & (j == 2), torch.zeros_like(value), value)
                tokens.append(encoder(value).tanh())
            token = torch.stack(tokens, dim=2)
            available = mask & ~((self.arm_kind[:, None, None] == 5) & (torch.arange(cfg.source_channels, device=x.device)[None, None, :] == 2))
            available = available & (self.arm_kind[:, None, None] != 0)
            score = (token * self.query(context).unsqueeze(2)).sum(-1) / 4.0
            score = torch.where(self.arm_kind[:, None, None] == 2, torch.zeros_like(score), score)
            score = score.masked_fill(~available, -torch.inf)
            null = torch.zeros_like(score[..., :1])
            weight = torch.softmax(torch.cat((score, null), dim=-1), dim=-1)[..., :cfg.source_channels]
            fused = (token * weight.unsqueeze(-1)).flatten(2)
            hidden = self.first(torch.cat((context, fused, base.unsqueeze(-1)), dim=-1))
            hidden = hidden + self.second(hidden)
            terms = self.coefficient(hidden).tanh() * x[..., :cfg.coefficient_terms]
            shift = 0.03 * terms.sum(-1) + 0.20 * self.residual(hidden).tanh().squeeze(-1)
            delta = cfg.final_cap * torch.tanh(shift / cfg.final_cap)
            return base + delta, delta, weight

    return torch, NoVideoFusion()


__all__ = ["ARM_NAMES", "NoVideoConfig", "build_no_video_model"]
