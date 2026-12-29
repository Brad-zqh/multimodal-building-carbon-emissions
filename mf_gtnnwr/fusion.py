"""Six-source, ten-arm model used for the aligned comparisons."""

import math


def model_type():
    import torch
    from torch import nn
    from torch.nn import functional as F

    class Linear(nn.Module):
        def __init__(self, A, i, o, zero=False):
            super().__init__()
            one = nn.Linear(i, o)
            if zero:
                nn.init.zeros_(one.weight)
                nn.init.zeros_(one.bias)
            self.weight = nn.Parameter(one.weight.T[None].repeat(A, 1, 1))
            self.bias = nn.Parameter(one.bias[None, None].repeat(A, 1, 1))

        def forward(self, x):
            return torch.bmm(x, self.weight) + self.bias

    class Norm(nn.Module):
        def __init__(self, A, width):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(A, 1, width))
            self.bias = nn.Parameter(torch.zeros(A, 1, width))

        def forward(self, x):
            return F.layer_norm(x, (x.shape[-1],), eps=1e-5) * self.weight + self.bias

    class Fusion(nn.Module):
        def __init__(self, A, cw, widths, terms, specs):
            super().__init__()
            self.encoder = Linear(A, cw - 1, 32)
            self.sources = nn.ModuleList(
                nn.Sequential(Linear(A, w, 32)) for w in widths
            )
            self.norm = Norm(A, 32)
            self.qkv = Linear(A, 32, 96)
            self.ff = nn.Sequential(Linear(A, 32, 64), nn.GELU(), Linear(A, 64, 32))
            self.out = nn.Sequential(Norm(A, 32), Linear(A, 32, 1))
            self.proximity = nn.Sequential(
                Linear(A, 2, 16), nn.GELU(), Linear(A, 16, 1, True)
            )
            self.local = Linear(A, 96, 32, True)
            self.coefficient = Linear(A, 32, terms, True)
            self.register_buffer(
                "temporal",
                torch.tensor([[1.0, float(c["temporal"])] for c in specs])[
                    :, None, None, :
                ],
            )
            self.register_buffer("slopes", torch.tensor([1.0] * 9 + [0.0])[:, None])

        def forward(self, f, ix):
            dist = f["distance"][ix][None] * self.temporal
            a, n = dist.shape[:2]
            mod = self.proximity(dist.clamp(0, 8).flatten(1, 2)).reshape(a, n, 96)
            prox = (
                torch.exp(-0.5 * dist.square().sum(-1))
                * (1 + 0.5 * mod.tanh())
                * f["enabled"]
            )
            state = self.encoder(f["context"][:, ix, :-1]) + 0.035 * self.local(prox)
            mask = f["mask"][:, ix]
            # Inactive sources are excluded. The context token is always available.
            tokens = torch.stack(
                [state]
                + [
                    m(v[:, ix] * mask[:, :, j, None])
                    for j, (m, v) in enumerate(zip(self.sources, f["sources"]))
                ],
                2,
            )
            q, k, v = (
                self.qkv(self.norm(tokens.flatten(1, 2)))
                .reshape(a, n, 7, 3, 4, 8)
                .permute(3, 0, 1, 4, 2, 5)
            )
            score = (q[:, :, :, :1, :] * k).sum(-1) / math.sqrt(8)
            valid = torch.cat([torch.ones_like(mask[:, :, :1]), mask], 2)
            score = score.masked_fill(~valid[:, :, None, :], -torch.inf)
            w = score.softmax(-1)
            h = state + (w[..., None] * v).sum(3).reshape(a, n, 32)
            h = h + self.ff(h)
            correction = (
                0.075
                * (self.coefficient(h).tanh() * f["terms"][:, ix]).sum(-1)
                * self.slopes
            )
            raw = f["target"].median() + self.out(h).squeeze(-1) + correction
            return raw, correction, w.mean(2)[:, :, 1:] * mask

    return torch, Fusion
