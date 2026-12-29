"""Property-level metrics and fixed-area screening for aligned predictions."""

import math
import numpy as np

NAMES = ("MAE", "RMSE", "R2", "tail_MAE", "recall")


def _vector(v, name, *, positive=False, n=None):
    x = np.asarray(v, dtype=float)
    if (
        x.ndim != 1
        or x.size == 0
        or (n is not None and x.size != n)
        or not np.isfinite(x).all()
    ):
        raise ValueError(
            f"{name}: expected a finite, non-empty vector of the requested length"
        )
    if positive and np.any(x <= 0):
        raise ValueError(f"{name}: all values must be positive")
    return x


def score_window(observed, predicted):
    """Score a single held-out set. Recall is a percentage. Stable order resolves ties."""
    y = _vector(observed, "observed")
    p = _vector(predicted, "predicted", n=len(y))
    e = p - y
    den = np.sum((y - y.mean()) ** 2)
    n = math.ceil(len(y) * 0.1)
    tail = np.argsort(-y, kind="stable")[:n]
    selected = np.argsort(-p, kind="stable")[:n]
    return dict(
        MAE=float(np.abs(e).mean()),
        RMSE=float(np.sqrt(np.mean(e**2))),
        R2=float(1 - np.sum(e**2) / den) if den > 0 else float("nan"),
        tail_MAE=float(np.abs(e[tail]).mean()),
        recall=float(np.isin(selected, tail).sum() / n * 100),
    )


def score_windows(observed, predicted, windows):
    """One score per window, then the unweighted mean. Windows may overlap."""
    y = _vector(observed, "observed")
    p = _vector(predicted, "predicted", n=len(y))
    w = np.asarray(windows)
    if w.shape != y.shape:
        raise ValueError("Provide a window ID for each prediction")
    if w.dtype.kind == "f" and not np.all(np.isfinite(w)):
        raise ValueError("Missing or infinite window ID")
    scores = {k: score_window(y[w == k], p[w == k]) for k in np.unique(w)}
    means = {k: float(np.mean([s[k] for s in scores.values()])) for k in NAMES}
    return scores, means


def _fill(area, order, budget):
    """Allocate area down a priority list, allowing a fraction at the cutoff."""
    a = area[order]
    if (
        not np.isfinite(budget)
        or budget < -1.0e-7
        or budget > a.sum() + max(1.0e-7, a.sum() * 1.0e-12)
    ):
        raise ValueError("Infeasible area budget")
    out = np.zeros_like(area, dtype=float)
    if not len(order):
        return out
    if np.isclose(budget, a.sum(), rtol=1e-14, atol=1.0e-8):
        out[order] = a
    else:
        out[order] = np.clip(budget - np.r_[0.0, np.cumsum(a[:-1])], 0.0, a)
    return out


def _identifiers(v, n):
    x = np.asarray(v).astype(str)
    if x.shape != (n,) or np.unique(x).size != n:
        raise ValueError(
            "Expected one distinct identifier per property within a window"
        )
    return x


def screen_by_area(
    observed, predicted, area, uses, identifiers, share=0.2, *, by_intensity=True
):
    """Separate use composition from within-use selection in a single window.

    Returns coverage of reported emissions (percent), and two contributions
    to the difference from uniform treatment (percentage points).
    """
    y = _vector(observed, "observed")
    if np.any(y < 0) or y.sum() <= 0:
        raise ValueError("Need non-negative reported emissions and positive total")
    p = _vector(predicted, "predicted", n=len(y))
    a = _vector(area, "area", positive=True, n=len(y))
    types = np.asarray(uses)
    if types.shape != y.shape or not 0 <= share <= 1:
        raise ValueError("Invalid use vector or fraction")
    uid = _identifiers(identifiers, len(y))
    scores = p / a if by_intensity else p
    order = np.lexsort((uid, -scores))
    allocation = _fill(a, order, share * a.sum())
    _, code = np.unique(types, return_inverse=True)
    fraction = np.bincount(code, weights=allocation) / np.bincount(code, weights=a)
    covered = (allocation / a) @ y / y.sum() * 100
    reference = fraction[code] @ y / y.sum() * 100
    return dict(
        covered_pct=float(covered),
        use_mix_reference_pct=float(reference),
        composition_pp=float(reference - share * 100),
        within_use_pp=float(covered - reference),
        area_selected=allocation,
    )
