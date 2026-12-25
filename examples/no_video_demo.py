"""Run a deterministic synthetic forward pass of the no-video core."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from mf_gtnnwr.no_video_development import ARM_NAMES, build_no_video_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("outputs/no_video_demo.npz"))
    args = parser.parse_args()
    import torch

    torch.manual_seed(2026)
    n, width = 12, 10
    model_t, model = build_no_video_model(numeric_width=width)
    numeric = torch.randn(n, width)
    sources = tuple(torch.randn(n, 48) for _ in range(3))
    mask = torch.ones(n, 3, dtype=torch.bool)
    mask[::4, 2] = False
    baseline = torch.zeros(n, 1)
    distance = torch.rand(n, 1)
    lag = torch.rand(n, 1)
    permutation = torch.stack([torch.randperm(n) for _ in ARM_NAMES])
    eta, delta, attention = model(
        numeric, sources, mask, baseline, distance, lag, permutation=permutation,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        eta=eta.detach().cpu().numpy(),
        delta=delta.detach().cpu().numpy(),
        attention=attention.detach().cpu().numpy(),
    )
    print(f"arms={eta.shape[0]} observations={eta.shape[1]} channels={attention.shape[-1]}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
