"""Synthetic CUDA contract check. Run after installing the optional model dependencies."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch

from mf_gtnnwr.aligned import M, A, design, spec, tonnes
from mf_gtnnwr.packets import synthetic_packet, validate_packet, WIDTHS


def inventory_check():
    """Check both heads and the held-out/query path using the same toy arrays."""
    from mf_gtnnwr import inventory as app
    from mf_gtnnwr.application_model import modules

    rng = np.random.default_rng(27)
    width, n, h = 10, 128, 17
    total = n + h
    z = dict(
        X=rng.normal(size=(total, width + 280)).astype("float32"),
        area=rng.uniform(30, 250, total).astype("float32"),
        y=np.r_[rng.uniform(200, 600, n), np.full(h, np.nan)].astype("float32"),
        membership=np.ones((10, width + 280), np.float32),
        xy_km=rng.uniform(0, 12, (total, 2)).astype("float32"),
        reference=np.arange(96),
        source_effective=rng.random((total, 6)) > 0.3,
        fit_rows=n,
    )
    z["membership"][1, width:] = 0
    z["membership"][2, width + 22 :] = 0
    g = app.layout(width)
    f, r = app.design(torch, z, g, app.SETTINGS)
    query = {k: z[k][n:] for k in ["X", "area", "xy_km", "source_effective"]}
    query["membership"] = z["membership"]
    query["reference_xy_km"] = z["xy_km"][z["reference"][::4]]
    ridge = dict(ridge_beta=r["beta"], ridge_intercept=r["intercept"])
    ff = app.model_features(torch, query, g, ridge)
    torch.testing.assert_close(f["context"][:, n:], ff["context"], atol=3e-5, rtol=1e-5)
    for arch in ("A", "B"):
        net = modules()[2](
            10,
            f["context"].size(2),
            [s.shape[-1] for s in f["sources"]],
            f["terms"].shape[-1],
            arch,
        ).cuda()
        ix = torch.arange(0, 32, device="cuda")
        eta, delta, w = net(f, ix)
        loss = (eta - f["target"][ix][None]).square().mean()
        loss.backward()
        ts = [
            ix,
            eta,
            delta,
            w,
            loss,
            *net.parameters(),
            *[p.grad for p in net.parameters()],
        ]
        assert all(q is not None and q.is_cuda and torch.isfinite(q).all() for q in ts)
        assert not w[~f["mask"][:, ix]].any()
        state = net.state_dict()
        result = app.inventory_query(
            query, width, arch, [state] * 3, ridge, np.ones(10)
        )
        ref = app.predict(torch, app, net, f, 512)
        np.testing.assert_allclose(result, ref, atol=1.0e-4, rtol=2.0e-5)
    print("Inventory A/B synthetic gradient and query checks passed")


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 1024 * 2**20 / torch.cuda.get_device_properties(0).total_memory)
    )
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(42)
    z = synthetic_packet()
    n = validate_packet(z)
    f = design(z, n)
    net = M(A, f["context"].size(2), WIDTHS, f["terms"].size(-1), spec).cuda()
    ix = torch.arange(48, device="cuda")
    eta, d, w = net(f, ix)
    loss = torch.nn.functional.smooth_l1_loss(
        eta, f["target"][ix].expand_as(eta), beta=0.23
    )
    loss.backward()
    v = [
        ix,
        eta,
        d,
        w,
        *f["sources"],
        f["context"],
        f["terms"],
        f["target"],
        loss,
        *net.parameters(),
        *[p.grad for p in net.parameters()],
    ]
    if not all(t is not None and t.is_cuda and torch.isfinite(t).all() for t in v):
        raise RuntimeError("Failed CUDA, finiteness or gradient check")
    g = torch.stack([p[0].weight.grad.flatten(1).norm(dim=1) for p in net.sources], 1)
    assert g[0].sum() > 0 and g[1].sum() == 0
    # The local projection starts at zero. At initialization it receives a
    # gradient, while the upstream distance modulator is gated off. Probe
    # that path separately with a deterministic non-zero projection.
    assert (
        net.coefficient.weight.grad[0].norm() > 0
        and net.local.weight.grad[0].norm() > 0
    )
    assert net.proximity[2].weight.grad[0].norm() == 0
    net.zero_grad(set_to_none=True)
    with torch.no_grad():
        net.local.weight.copy_(
            torch.linspace(
                -0.04, 0.04, net.local.weight.numel(), device="cuda"
            ).view_as(net.local.weight)
        )
    probe = net(f, ix)[0]
    probe[0].square().mean().backward()
    g2 = net.proximity[2].weight.grad
    assert (
        g2.is_cuda
        and torch.isfinite(g2).all()
        and g2[0].norm() > 0
        and g2[8].norm() == 0
    )
    with torch.no_grad():
        net.eval()
        sl = slice(n, None)
        eta, _, w = net(f, sl)
        assert torch.all(w[~f["mask"][:, sl]] == 0)
        assert not w[0, 0].any()
        joint = f["mix"][sl] * eta + (1 - f["mix"][sl]) * f["anchor"][:, sl]
        y = tonnes(joint, f["area"][sl])
        assert y.shape == (A, len(z["area"]) - n)
        assert torch.isfinite(y).all() and (y >= 0).all()
        assert all(np.isfinite(z[f"s{i}"]).all() for i in range(len(WIDTHS)))
    inventory_check()
    torch.cuda.synchronize()
    print(
        f"CUDA synthetic check passed on {torch.cuda.get_device_name()}: {len(ix)} rows, {A} variants, peak reserved {torch.cuda.max_memory_reserved() / 2**20:.1f} MiB"
    )


if __name__ == "__main__":
    main()
