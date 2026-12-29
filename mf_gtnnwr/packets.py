"""Input contract for the six-source experiment. No model dependency."""

import numpy as np

WIDTHS = (35, 55, 32, 16, 16, 3)
ARMS = (
    "full",
    "coverage",
    "sat_only",
    "shuffled",
    "no_street",
    "no_text",
    "no_images",
    "no_time",
    "no_proximity",
    "no_coefficients",
)


def validate_packet(z):
    """Validate a prepared split. Also check unit IDs if passed separately.

    Row ordering is [fitting, held-out]. A target is required only for the
    fitting part. Check all structural assumptions before allocating GPU memory.
    """
    required = {"target", "area", "ctx", "xy", "yr", "eff", "shuf", "refs"} | {
        f"s{i}" for i in range(6)
    }
    missing = required.difference(z)
    if missing:
        raise ValueError(f"Missing packet keys: {sorted(missing)}")
    for k in sorted(required):
        if (
            not isinstance(z[k], np.ndarray)
            or z[k].dtype.kind not in "fiub"
            or not np.all(np.isfinite(z[k]))
        ):
            raise ValueError(f"Expected a finite numeric NumPy array for {k}")
    n, total = z["target"].size, z["area"].size
    if n < 96 or total <= n:
        raise ValueError("Require at least 96 fitting records and one held-out record")
    if z["ctx"].ndim != 2 or z["ctx"].shape[1] < 29:
        raise ValueError(
            "ctx: require 8 leading fields, one or more uses and 20 trailing fields"
        )
    shapes = {
        "target": (n,),
        "area": (total,),
        "ctx": (total, z["ctx"].shape[1]),
        "xy": (total, 2),
        "yr": (total,),
        "eff": (total, 6),
        "shuf": (6, total),
        "refs": (96,),
    }
    shapes.update({f"s{i}": (total, width) for i, width in enumerate(WIDTHS)})
    for name, expected in shapes.items():
        if z[name].shape != expected:
            raise ValueError(f"{name}: expected {expected}, got {z[name].shape}")
    if (z["area"] <= 0).any() or (z["target"] < 0).any():
        raise ValueError("Require positive floor areas and non-negative emissions")
    if z["yr"][:n].max() >= z["yr"][n:].min():
        raise ValueError("Validation rows must be later than all fitting rows")
    if (
        z["refs"].dtype.kind not in "iu"
        or (z["refs"] < 0).any()
        or (z["refs"] >= n).any()
        or np.unique(z["refs"]).size != 96
    ):
        raise ValueError("Expected 96 distinct reference indices from the fitting rows")
    if not np.isin(z["eff"], (0, 1)).all():
        raise ValueError("eff must be a binary availability mask")
    uses = z["ctx"][:, 8:-20]
    if not np.isin(uses, (0, 2)).all() or np.any(uses.sum(1) > 2):
        raise ValueError("Use indicators must be zero or twice a one-hot vector")
    if z["shuf"].dtype.kind not in "iu":
        raise ValueError("Source permutations require integer indices")
    for i, s in enumerate(z["shuf"]):
        if not np.array_equal(np.sort(s), np.arange(total)) or (s[:n] >= n).any():
            raise ValueError(
                "Source permutations must stay within fitting and validation sets"
            )
        if not np.array_equal(z["eff"][s, i], z["eff"][:, i]):
            raise ValueError("Shuffling cannot change the observed source mask")
    if "unit_id" in z:
        u = np.asarray(z["unit_id"])
        if u.shape != (total,) or np.intersect1d(u[:n], u[n:]).size:
            raise ValueError("Property identifiers must be separate across the split")
    return n


def synthetic_packet(seed=23):
    """A small array fixture for checking shapes and CUDA operations only."""
    rng = np.random.default_rng(seed)
    n, held, nuse = 192, 36, 4
    total = n + held
    yr = np.r_[np.repeat(np.arange(2014, 2018), 48), np.full(held, 2018)]
    xy = rng.uniform(0, 25, (48 + held, 2))
    ctx = rng.normal(size=(total, 28 + nuse))
    ctx[:, 7] = (yr - 2014) / 4.0
    ctx[:, 8:-20] = 2 * np.eye(nuse)[np.arange(total) % nuse]
    area = rng.uniform(40, 450, total)
    eff = rng.random((total, 6)) < np.array([0.6, 0.5, 0.4, 0.3, 0.3, 1.0])
    eff[n, :] = False
    z = dict(
        target=area[:n] * rng.uniform(0.5, 5, n),
        area=area,
        yr=yr,
        xy=np.vstack([np.tile(xy[:48], (4, 1)), xy[48:]]).astype("float32"),
        refs=rng.choice(n, size=96, replace=False),
        eff=eff,
        ctx=ctx.astype("float32"),
        unit_id=np.r_[np.tile(np.arange(48), 4), np.arange(48, 48 + held)],
    )
    shuf = []
    for j, w in enumerate(WIDTHS):
        z[f"s{j}"] = (rng.normal(size=(total, w)) * eff[:, j, None]).astype("float32")
        order = np.arange(total)
        for part in (np.arange(n), np.arange(n, total)):
            obs = part[eff[part, j]]
            order[obs] = rng.permutation(obs)
        shuf.append(order)
    z["shuf"] = np.asarray(shuf)
    return z
