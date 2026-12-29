"""Separate six-source inventory estimator. Requires prepared numeric arrays."""

import numpy as np
import os
import sys
import torch
from .application_model import modules

SETTINGS = {
    "sources": [
        "GSV",
        "Maps_text",
        "Maps_photo",
        "Flickr_image",
        "Flickr_text",
        "Landsat",
    ],
    "arms": [
        "full_joint",
        "numeric_only",
        "numeric_plus_coverage",
        "R_core_content_all_coverage",
        "drop_GSV",
        "drop_Maps_text",
        "drop_Maps_photo",
        "drop_Flickr_image",
        "drop_Flickr_text",
        "drop_Landsat",
    ],
    "ridge_penalties": [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0],
    "blend_grid": [0.0, 0.25, 0.5, 0.75, 1.0],
    "seeds": [42, 123, 2026],
}


def _cuda():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for inventory estimation")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
        raise RuntimeError("Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before starting Python")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)


def layout(width):
    """Column positions in the application design matrix for a fitted numeric vocabulary."""
    if not isinstance(width, int) or width < 1:
        raise ValueError("Missing numeric columns")
    i = width + 22
    ranges = {}
    for name, w in zip(SETTINGS["sources"], [22, 46, 56, 64, 64, 6]):
        ranges[name] = (i, i + w)
        i += w
    return dict(numeric_width=width, coverage_width=22, source_ranges=ranges)


def design(torch, data, g, m):
    X = torch.as_tensor(data["X"], device="cuda")
    membership = torch.as_tensor(data["membership"], device="cuda")
    n = int(data["fit_rows"])
    A = len(m["arms"])
    width = g["numeric_width"]
    end = width + g["coverage_width"]
    numerical = X[:, :width]
    area = torch.as_tensor(data["area"], device="cuda", dtype=torch.float32)
    y = torch.as_tensor(data["y"][:n], device="cuda", dtype=torch.float32)
    target = torch.log1p(y / area[:n])
    a = numerical[:n].double()
    b = target.double()
    mean = a.mean(0)
    ym = b.mean()
    z = a - mean
    eig, vec = torch.linalg.eigh(z.T @ z)
    eig = eig.clamp_min(0.0)
    penalty = torch.tensor(m["ridge_penalties"], device="cuda", dtype=torch.float64)
    scale = (eig[:, None] + penalty).reciprocal()
    coef = vec @ ((vec.T @ (z.T @ (b - ym)))[:, None] * scale)
    gcv = (b[:, None] - ym - z @ coef).square().mean(0) / (
        1 - (1 + (eig[:, None] * scale).sum(0)) / n
    ).square()
    chosen = gcv.argmin()
    beta = coef[:, chosen]
    intercept = ym - mean @ beta
    terms = torch.cat(
        (intercept.expand(len(X), 1), numerical.double() * beta), 1
    ).float()
    anchor = terms.sum(1)
    xy = torch.as_tensor(data["xy_km"], device="cuda")
    refs = torch.as_tensor(data["reference"][::4], device="cuda", dtype=torch.long)
    radial = torch.exp(-0.5 * (torch.cdist(xy, xy[refs]) / 4).square())
    context = torch.cat(
        (
            (X[None] * membership[:, None])[:, :, :end],
            radial[None].expand(A, -1, -1),
            anchor[None, :, None].expand(A, -1, 1).clamp(0, 20),
        ),
        2,
    )
    values = []
    active = []
    effective = torch.as_tensor(
        data["source_effective"], device="cuda", dtype=torch.bool
    )
    for j, s in enumerate(m["sources"]):
        lo, hi = g["source_ranges"][s]
        values.append(X[None, :, lo:hi] * membership[:, None, lo:hi])
        active.append(effective[None, :, j] & membership[:, lo:hi].any(1)[:, None])
    mask = torch.stack(active, 2)
    assert all(v.is_cuda for v in (context, terms, anchor, y, target, area, mask))
    return dict(
        context=context,
        sources=values,
        mask=mask,
        terms=terms,
        anchor=anchor,
        area=area,
        y=y,
        target=target,
        n=n,
    ), dict(beta=beta, intercept=intercept, penalty=penalty[chosen])


def predict(torch, u, model, f, batch):
    result = []
    n = f["n"]
    with torch.inference_mode():
        for i in range(n, len(f["area"]), batch):
            eta, _, _ = model(f, slice(i, i + batch))
            result.append(
                u.tonnes(torch, eta, f["area"][i : i + batch]).double().cpu().numpy()
            )
    return np.concatenate(result, 1)


def tonnes(torch, eta, area):
    return torch.expm1(eta.clamp(0, 25)) * area


def model_features(torch, data, g, state):
    X = torch.as_tensor(data["X"], device="cuda")
    member = torch.as_tensor(data["membership"], device="cuda")
    A = len(member)
    width = g["numeric_width"]
    end = width + g["coverage_width"]
    num = X[:, :width]
    beta = state["ridge_beta"]
    intercept = state["ridge_intercept"]
    assert beta.is_cuda and len(beta) == width
    terms = torch.cat((intercept.expand(len(X), 1), num.double() * beta), 1).float()
    anchor = terms.sum(1)
    xy = torch.as_tensor(data["xy_km"], device="cuda")
    refs = torch.as_tensor(data["reference_xy_km"], device="cuda")
    radial = torch.exp(-0.5 * (torch.cdist(xy, refs) / 4).square())
    context = torch.cat(
        (
            (X[None] * member[:, None])[:, :, :end],
            radial[None].expand(A, -1, -1),
            anchor[None, :, None].expand(A, -1, 1).clamp(0, 20),
        ),
        2,
    )
    effective = torch.as_tensor(
        data["source_effective"], device="cuda", dtype=torch.bool
    )
    values = []
    masks = []
    for j, s in enumerate(
        ("GSV", "Maps_text", "Maps_photo", "Flickr_image", "Flickr_text", "Landsat")
    ):
        lo, hi = g["source_ranges"][s]
        values.append(X[None, :, lo:hi] * member[:, None, lo:hi])
        masks.append(effective[None, :, j] & member[:, lo:hi].any(1)[:, None])
    return dict(
        context=context,
        sources=values,
        mask=torch.stack(masks, 2),
        terms=terms,
        anchor=anchor,
        area=torch.as_tensor(data["area"], device="cuda", dtype=torch.float32),
        n=0,
    )


def choose_architecture(earlier):
    """Select A or B and per-arm blend weights from earlier validation windows.

    Each item contains base (n,), target (n,), A and B (3 seeds,10 arms,n).
    All arrays are in tonnes. Call with one split and only earlier years.
    """
    if not earlier:
        raise ValueError("At least one earlier validation window is required")
    scores = {}
    for arch in ["A", "B"]:
        records = []
        for z in earlier:
            y = np.asarray(z["target"])
            b = np.asarray(z["base"])
            p = np.asarray(z[arch])
            if (
                y.ndim != 1
                or not y.size
                or b.shape != y.shape
                or p.shape != (3, 10, len(y))
                or any(not np.isfinite(a).all() for a in (y, b, p))
            ):
                raise ValueError("Invalid inner validation arrays")
            p = p.mean(0)
            records.append(
                [np.abs(b + c * (p - b) - y).mean(1) for c in SETTINGS["blend_grid"]]
            )
        scores[arch] = np.mean(records, 0)
    _, _, chosen = min((s[j, 0], j, a) for a, s in scores.items() for j in range(5))
    return chosen, np.asarray(SETTINGS["blend_grid"])[scores[chosen].argmin(0)]


def fit_inventory(z, width, architecture, *, states=False):
    """Fit a single split and architecture on prepared data. Optional states stay in memory."""
    _cuda()
    if architecture not in ["A", "B"]:
        raise ValueError("Choose A or B")
    n = int(z["fit_rows"])
    if (
        n <= 0
        or n >= len(z["X"])
        or not np.all(np.isnan(z["y"][n:]))
        or not np.all(np.isfinite(z["y"][:n]))
    ):
        raise ValueError("Fitting outcomes must be finite and validation labels masked")
    if (
        np.asarray(z["membership"]).shape != (10, width + 280)
        or len(z["reference"]) != 96
        or not np.isin(z["reference"], np.arange(n)).all()
    ):
        raise ValueError("Check membership and reference rows")
    net = sys.modules[__name__]
    m = SETTINGS
    g = layout(width)
    f, r = design(torch, z, g, m)
    AB = modules()[2]
    k = 10
    epochs = [24]

    def make():
        return AB(
            k,
            f["context"].shape[-1],
            [s.shape[-1] for s in f["sources"]],
            f["terms"].shape[-1],
            architecture,
        ).cuda()

    preds = {
        "base": net.tonnes(torch, f["anchor"][n:], f["area"][n:]).double().cpu().numpy()
    }
    fitted = []
    for seed in m["seeds"]:
        torch.manual_seed(seed)
        model = make()
        opt = torch.optim.AdamW(
            model.parameters(), lr=0.002, weight_decay=0.05, fused=True
        )
        gen = torch.Generator(device="cuda").manual_seed(seed)
        unit = torch.quantile(f["y"], 0.75).clamp_min(1.0)
        history = []
        grad = torch.zeros(k, 6, device="cuda")
        for e in range(1, max(epochs) + 1):
            model.train()
            total = torch.zeros(k, device="cuda")
            for j, ix in enumerate(
                torch.randperm(n, device="cuda", generator=gen).split(512)
            ):
                opt.zero_grad(set_to_none=True)
                eta, delta, weight = model(f, ix)
                loss = torch.nn.functional.smooth_l1_loss(
                    eta,
                    f["target"][ix][None].expand_as(eta),
                    beta=0.4,
                    reduction="none",
                ).mean(1)
                mae = (
                    (net.tonnes(torch, eta, f["area"][ix]) - f["y"][ix][None])
                    .abs()
                    .mean(1)
                )
                loss = loss + (0.12 * delta.square().mean(1) + 0.20 * mae / unit)
                loss.sum().backward()
                if j == 0 and e == 1:
                    assert all(
                        p.is_cuda and p.grad is not None and p.grad.is_cuda
                        for p in model.parameters()
                    ) and all(
                        k0.is_cuda
                        for k0 in [ix, eta, weight, loss, f["target"], *f["sources"]]
                    )
                    assert (weight[~f["mask"][:, ix]] == 0).all()
                norm = sum(
                    p.grad.flatten(1).square().sum(1) for p in model.parameters()
                ).sqrt()
                factor = (1 / (norm + 1e-6)).clamp(max=1.0)
                if e <= 2 or e in epochs:
                    grad = torch.maximum(
                        grad,
                        torch.stack(
                            [
                                src[0].weight.grad.flatten(1).norm(dim=1)
                                for src in model.sources
                            ],
                            1,
                        ),
                    )
                for p in model.parameters():
                    p.grad.mul_(factor.reshape((k,) + (1,) * (p.ndim - 1)))
                opt.step()
                total += loss.detach() * len(ix)
            history.append((total / n).tolist())
            assert np.isfinite(history[-1]).all()
            if e in epochs:
                model.eval()
                pp = net.predict(torch, net, model, f, 1024)
                assert np.isfinite(pp).all()
                preds.setdefault("p" + str(e), []).append(pp)

        if states:
            fitted.append(
                {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            )
        del model, opt
    out = dict(base=preds["base"], network=np.stack(preds["p24"]))
    if states:
        out.update(
            weights=fitted,
            ridge=dict(ridge_beta=r["beta"], ridge_intercept=r["intercept"]),
        )
    return out


def inventory_query(query, width, architecture, weights, ridge, alpha):
    """Evaluate an application query and average the three tonne-scale predictions."""
    _cuda()
    c = np.asarray(alpha).reshape(-1, 1)
    if (
        architecture not in ("A", "B")
        or len(weights) != 3
        or c.shape != (10, 1)
        or not np.isin(c, SETTINGS["blend_grid"]).all()
    ):
        raise ValueError("Provide an A/B fit for three seeds and ten blend weights")
    g = layout(width)
    f = model_features(torch, query, g, ridge)
    model = modules()[2](
        10,
        f["context"].shape[-1],
        [s.shape[-1] for s in f["sources"]],
        f["terms"].shape[-1],
        architecture,
    ).cuda()
    ref = tonnes(torch, f["anchor"], f["area"]).double().cpu().numpy()
    y = []
    for state in weights:
        model.load_state_dict(state)
        model.eval()
        raw = predict(torch, sys.modules[__name__], model, f, 512)
        y.append(ref + c * (raw - ref))
    return np.mean(y, axis=0)
