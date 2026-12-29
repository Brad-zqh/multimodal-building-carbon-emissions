"""CUDA model design, refitting and prediction on a prepared six-source packet.

Start Python with CUBLAS_WORKSPACE_CONFIG=:4096:8 for deterministic CUDA
operations. No training occurs during import. No file or network access.
"""

import os
import time
import numpy as np
import torch as t
from .fusion import model_type
from .packets import validate_packet, WIDTHS, ARMS

M = model_type()[1]
A = len(ARMS)
spec = [
    dict(representation="identity", temporal=i not in (7, 8), gamma=0.22)
    for i in range(A)
]


def dev(q, dt=t.float32):
    return t.as_tensor(q, device="cuda", dtype=dt)


def design(z, n):
    x = dev(z["ctx"])
    yr = dev(z["yr"])
    xy = dev(z["xy"])
    ref = dev(z["refs"], t.long)
    area = dev(z["area"])
    y = dev(z["target"])
    target = t.log1p(y / area[:n])
    assert len(y) == n and ref.max() < n and yr[:n].max() < yr[n:].min()
    use = x[:, 8:-20] / 2
    sz = x[:, 0:1].clamp(-3, 3)
    age = x[:, 1:2].clamp(-3, 3)
    # Estimate year effects as deviations from a last-observed-year forecast.
    # Carry a learned regime intercept forward. No new year effects are fitted to held data.
    time = x[:, 7:8]
    t0 = time[:n].max()
    carried = time.clamp_max(t0)
    post = ((yr[:, None] >= 2020) & (yr[:n].max() >= 2020)).float()
    weather = x[:, 3:5].clamp(min=x[:n, 3:5].amin(0), max=x[:n, 3:5].amax(0))
    a = t.cat(
        [
            t.ones_like(sz),
            x[:, :3],
            weather,
            x[:, 5:7],
            carried,
            use * 4,
            x[:, -17:] * 0.27,
        ],
        1,
    )
    extra = (
        t.cat(
            [
                sz.square(),
                age.square(),
                sz * age,
                sz.abs(),
                age.abs(),
                use * age,
                use * sz,
            ],
            1,
        )
        * 0.4
    )
    reg = t.cat([post * 2.5, post * use * 1.2, carried * use * 0.45], 1)
    u = target.double()

    def solve(h):
        h = h.double()
        train = h[:n]
        penalty = t.eye(h.size(1), device="cuda", dtype=t.float64) * 36
        penalty[0, 0] = 0.001
        aw = (area[:n] / area[:n].median()).clamp(0.5, 3.0).sqrt().double()
        wt = aw * t.exp(0.09 * (yr[:n] - yr[:n].max())).double()
        w = wt
        for _ in range(7):
            left = train.T * w
            beta = t.linalg.solve(left @ train + penalty, left @ u)
            err = (u - train @ beta).abs()
            w = wt * (0.17 / err.clamp_min(0.17))
        return (h * beta).float()

    terms = t.stack(
        [
            solve(t.cat([a, extra, reg], 1)),
            solve(t.cat([a, extra, t.zeros_like(reg)], 1)),
        ]
    )
    # Same-coordinate/use differences reduce changes in reporting composition.
    unit, _ix = np.unique(
        np.c_[z["xy"][:n], z["ctx"][:n, 8:-20]], axis=0, return_inverse=True
    )
    idx = dev(_ix, t.long)

    def within(q):
        q = q.double()
        # COO incidence is fixed; use a sorted segment sum for deterministic CUDA.
        order = t.argsort(idx, stable=True)
        ends = dev(np.bincount(_ix).cumsum(), t.long)
        cs = t.cat([q.new_zeros(1, q.size(1)), q[order].cumsum(0)])
        starts = t.cat([ends.new_zeros(1), ends[:-1]])
        means = (cs[ends] - cs[starts]) / (ends - starts)[:, None]
        return q - means[idx]

    temporal = t.cat([weather, carried, reg], 1).double()
    wx = within(temporal[:n])
    wy = within(u[:, None])[:, 0]
    weights = t.ones_like(wy)
    eye = t.eye(wx.size(1), device="cuda", dtype=t.float64)
    for _ in range(7):
        lhs = wx.T * weights
        b = t.linalg.solve(lhs @ wx + 48 * eye, lhs @ wy)
        weights = 0.12 / (wy - wx @ b).abs().clamp_min(0.12)
    drift = (temporal * b).float()
    h = t.cat([a, extra, reg], 1)
    cols = (4, 5, 8)
    assert t.equal(h[:, cols], temporal[:, :3].float()) and t.equal(
        h[:, 6:8], x[:, 5:7]
    )
    h[:, cols] = 0
    h[:, -reg.size(1) :] = 0
    assert t.equal(h[:, 6:8], x[:, 5:7]) and not h[:, 8].any()
    u = u - drift[:n].double().sum(1)
    lv = solve(h)
    lv[:, cols] = drift[:, :3]
    assert t.equal(lv[:, cols], drift[:, :3])
    lv[:, -reg.size(1) :] = drift[:, 3:]
    terms = 0.5 * (terms + lv[None])
    # Partial pooling of fragile interactions for areas with sparse support.
    core = t.cat([t.ones_like(sz), x[:, :5], time, use * 4], 1).double()
    prior = t.eye(core.size(1), device="cuda", dtype=t.float64) * 32
    prior[0, 0] = 1.0e-4
    core_parts = (
        core
        * t.linalg.solve(core[:n].T @ core[:n] + prior, core[:n].T @ target.double())
    ).float()
    low, high = t.quantile(area[:n].log(), dev([0.99, 1.0]))
    scale = ((area.log() - low) / (high - low).clamp_min(0.1)).clamp(0, 1)
    scale = scale.square() * (3 - 2 * scale)
    terms = terms[:1] * (1 - 0.80 * scale[None, :, None])
    terms = t.cat([terms, (0.80 * scale[:, None] * core_parts)[None]], 2)

    anchor = terms.sum(2)
    ai = dev([0] * 10, t.long)
    xy_d = t.cdist(xy, xy[ref]) / 4.0
    yr_d = (yr[:, None] - yr[ref]).abs() / 5.0
    active = dev(z["eff"], t.bool)[None].repeat(A, 1, 1)
    active[1] = False
    active[2, :, :5] = False
    active[4, :, 0] = False
    active[5, :, [1, 4]] = False
    active[6, :, [0, 2, 3]] = False
    vs = []
    for j in range(6):
        v = dev(z["s%d" % j])
        v0 = v[None].repeat(A, 1, 1)
        v0[3] = v[dev(z["shuf"][j], t.long)]
        vs.append(v0)
    counts = use[:n].T @ active[0, :n].float()
    support = use @ (counts / (counts + 80.0))
    # Reliability relative to the learned source default. Coverage fixed in all ablations.
    available = active[0, :, :5].float()
    quality = (available * support[:, :5]).sum(1) / available.sum(1).clamp_min(1.0)
    mix = (0.15 + 0.35 * quality) * (1 - 0.8 * scale)
    for j in range(6):
        vs[j] = vs[j] * support[None, :, j, None]
    limit = (
        0.04 * y.median() / (area[None] * anchor[ai].clamp(0, 20).exp()).clamp_min(1)
    )
    f = dict(
        mix=mix,
        support=support,
        limit=limit,
        context=t.cat([x[None].expand(A, -1, -1), anchor[ai, :, None]], 2),
        terms=terms[ai],
        anchor=anchor[ai],
        sources=vs,
        mask=active,
        enabled=dev([1] * 8 + [0, 1])[:, None, None],
        distance=t.stack([xy_d, yr_d], 2),
        area=area,
        target=target,
        y=y,
    )
    assert all(v.is_cuda and t.isfinite(v).all() for v in [*vs, x, anchor, target])
    return f


def tonnes(eta, area):
    return t.expm1(eta.clamp(0, 20)) * area


def fit_packet(z):
    """Refit all ten variants for three seeds. The target contains fitting rows only.

    Returns seed by arm by held-out predictions (tonnes), mean attention per
    source, raw predictions for the full arm, baseline and device diagnostics.
    This call sets process-wide PyTorch determinism and disables TF32.
    """
    if not t.cuda.is_available():
        raise RuntimeError("This training procedure requires CUDA")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
        raise RuntimeError("Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before starting Python")
    n = validate_packet(z)
    t.backends.cuda.matmul.allow_tf32 = False
    t.backends.cudnn.allow_tf32 = False
    t.use_deterministic_algorithms(True)
    f = design(z, n)
    if not all(
        value.is_cuda
        for value in [
            f["target"],
            *f["sources"],
            f["terms"],
            f["mask"],
            f["distance"],
            f["context"],
        ]
    ):
        raise RuntimeError("A design tensor is off the GPU")

    def make():
        return M(A, f["context"].size(2), WIDTHS, f["terms"].size(-1), spec).cuda()

    @t.no_grad()
    def predict(model):
        model.eval()
        ix = slice(n, None)
        eta, delta, w = model(f, ix)
        assert (w[~f["mask"][:, ix]] == 0).all()
        return (
            tonnes(
                eta * f["mix"][ix] + f["anchor"][:, ix] * (1 - f["mix"][ix]),
                f["area"][ix],
            )
            .cpu()
            .double()
            .numpy(),
            w.mean(1).cpu().numpy(),
            tonnes(eta[0], f["area"][ix]).cpu().double().numpy(),
        )

    pred = []
    records = []
    att = []
    raw = []
    area = f["area"]
    wt = (area[:n] / area[:n].median()).clamp(0.5, 3).sqrt()
    for seed in [42, 123, 2026]:
        t.manual_seed(seed)
        gen = t.Generator(device="cuda").manual_seed(seed)
        net = make()
        opt = t.optim.AdamW(net.parameters(), lr=0.0015, weight_decay=0.02, fused=True)
        t.cuda.synchronize()
        tick = time.monotonic()
        for e in range(12):
            for b, ix in enumerate(
                t.randperm(n, device="cuda", generator=gen).split(1024)
            ):
                opt.zero_grad(set_to_none=True)
                eta, delta, w = net(f, ix)
                loss = t.nn.functional.smooth_l1_loss(
                    eta,
                    f["target"][ix][None].expand_as(eta),
                    beta=0.23,
                    reduction="none",
                )
                joint = eta * f["mix"][ix] + f["anchor"][:, ix] * (1 - f["mix"][ix])
                bridge = t.nn.functional.smooth_l1_loss(
                    joint,
                    f["target"][ix][None].expand_as(joint),
                    beta=0.23,
                    reduction="none",
                )
                cost = ((loss + 0.25 * bridge) * wt[ix]).mean(1)
                cost.sum().backward()
                if b == 0 and e in [0, 1, 11]:
                    assert all(
                        v.is_cuda and t.isfinite(v).all()
                        for v in [
                            f["target"][ix],
                            loss,
                            joint,
                            bridge,
                            eta,
                            cost,
                            ix,
                            *net.parameters(),
                            *[q.grad for q in net.parameters()],
                        ]
                    )
                if b == 0 and e == 1:
                    assert all(
                        v.is_cuda and t.isfinite(v).all()
                        for v in [
                            ix,
                            eta,
                            w,
                            cost,
                            delta,
                            *net.parameters(),
                            *[p.grad for p in net.parameters()],
                        ]
                    )
                    grad = t.stack(
                        [p[0].weight.grad.flatten(1).norm(dim=1) for p in net.sources],
                        1,
                    )
                    assert (
                        grad[0].sum() > 0
                        and grad[1].sum() == 0
                        and net.proximity[2].weight.grad[0].norm() > 0
                        and net.coefficient.weight.grad[0].norm() > 0
                    )
                    startloss = cost.tolist()
                    gradient = grad.sum(1).tolist()
                opt.step()
        t.cuda.synchronize()
        elapsed = time.monotonic() - tick
        p, a, rawp = predict(net)
        assert np.isfinite(p).all()
        raw.append(rawp)
        records.append(
            dict(
                seed=seed,
                seconds=elapsed,
                source_gradient_norms=gradient,
                arm_loss=[startloss, cost.tolist()],
            )
        )
        pred.append(p)
        att.append(a)
        del net, opt
    return dict(
        pred=np.stack(pred),
        raw=np.stack(raw),
        weight=np.stack(att),
        prior=tonnes(f["anchor"][0, n:], f["area"][n:]).cpu().numpy(),
        diagnostics=records,
    )
