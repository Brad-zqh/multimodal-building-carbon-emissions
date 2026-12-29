"""Floor-area allocation from an externally supplied property inventory.

The functions neither fit a stock model nor assign census income quartiles.
"""

import numpy as np
from .evaluation import _fill, _vector, _identifiers


def _midrank(v):
    _, code, count = np.unique(v, return_inverse=True, return_counts=True)
    return (np.cumsum(count) - (count - 1) / 2)[code]


def reallocate(area, emissions, identifiers, group, assigned):
    """Keep the assigned floor area of each group, then take its highest intensities."""
    a = _vector(area, "area", positive=True)
    y = _vector(emissions, "emissions", n=len(a))
    fixed = _vector(assigned, "assigned", n=len(a))
    uid = _identifiers(identifiers, len(a))
    g = np.asarray(group)
    if g.shape != a.shape or (y < 0).any() or (fixed < 0).any() or (fixed > a).any():
        raise ValueError("Invalid allocation, emissions or group vector")
    if g.dtype.kind == "f" and not np.isfinite(g).all():
        raise ValueError("Invalid group ID")
    order = np.lexsort((uid, -y / a))
    result = np.zeros_like(a)
    for level in np.unique(g):
        ix = order[g[order] == level]
        result += _fill(a, ix, fixed[ix].sum())
    return result


def retrofit_plans(
    area, emissions, income, quartile, identifiers, share=0.20, *, minimum_q1=None
):
    """Allocate the same total floor area in four plans.

    Inputs are property vectors. Quartiles 1..4 are determined among eligible
    tracts (1 is lowest), then assigned to their properties. The mixed policy
    averages property ranks for higher intensity and lower tract income.
    Specify minimum_q1 as a fraction of all Q1 floor area to add a fifth plan.
    """
    a = _vector(area, "area", positive=True)
    y = _vector(emissions, "emissions", n=len(a))
    inc = _vector(income, "income", n=len(a))
    q = _vector(quartile, "quartile", n=len(a))
    uid = _identifiers(identifiers, len(a))
    if not 0 <= share <= 1 or np.any(y < 0) or not np.isin(q, [1, 2, 3, 4]).all():
        raise ValueError("Invalid target area, emissions or quartile")
    intensity = y / a
    ranks = (_midrank(intensity) + _midrank(-inc)) * 0.5
    carbon = np.lexsort((uid, -intensity))
    orders = {
        "carbon_first": carbon,
        "mixed": np.lexsort((uid, -ranks)),
        "income_first": np.lexsort((uid, -intensity, inc)),
    }
    budget = share * a.sum()
    plans = {key: _fill(a, order, budget) for key, order in orders.items()}
    plans["quartile"] = reallocate(a, y, uid, q, plans["mixed"])
    if minimum_q1 is not None:
        if not 0 <= minimum_q1 <= 1 or not np.any(q == 1):
            raise ValueError("Expected a fraction in [0,1] and a non-empty Q1")
        treated = plans["carbon_first"][q == 1].sum()
        minimum = minimum_q1 * a[q == 1].sum()
        if minimum > budget + 1.0e-7:
            raise ValueError("The Q1 minimum exceeds the available area")
        limit = max(minimum, treated)
        plans["minimum_q1"] = _fill(a, carbon[q[carbon] == 1], limit) + _fill(
            a, carbon[q[carbon] != 1], max(0, budget - limit)
        )
    return plans


def potential_savings(area, emissions, assigned, rate=0.20):
    """Annual avoided emissions per property under a stated fractional reduction.

    Use identical assigned-area arrays for a fixed-list weather comparison.
    """
    a = _vector(area, "area", positive=True)
    y = _vector(emissions, "emissions", n=len(a))
    b = _vector(assigned, "assigned", n=len(a))
    r = np.asarray(rate, dtype=float)
    if (
        r.shape not in ((), a.shape)
        or not np.isfinite(r).all()
        or np.any((r < 0) | (r > 1))
    ):
        raise ValueError(
            "Expected a reduction fraction or a vector of fractions in [0,1]"
        )
    if (y < 0).any() or np.any((b < 0) | (b > a)):
        raise ValueError("Invalid emissions or treated area")
    return r * y * (b / a)
