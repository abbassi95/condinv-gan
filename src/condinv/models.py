"""Generator: residual U-Net conditioned on the requested hue with FiLM."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _gn(c: int, affine: bool = True) -> nn.GroupNorm:
    return nn.GroupNorm(min(8, c // 4), c, affine=affine)


class EncBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1)
        self.n1, self.n2 = _gn(cout), _gn(cout)

    def forward(self, x):
        x = F.leaky_relu(self.n1(self.conv1(x)), 0.2)
        return F.leaky_relu(self.n2(self.conv2(x)), 0.2)


class FiLMBlock(nn.Module):
    """Two 3x3 convs; the second is normalised without affine and modulated by (1 + gamma, beta)."""

    def __init__(self, cin: int, cout: int, cond_dim: int):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, 1, 1)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1)
        self.n1, self.n2 = _gn(cout), _gn(cout, affine=False)
        self.film = nn.Linear(cond_dim, 2 * cout)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, x, e):
        x = F.leaky_relu(self.n1(self.conv1(x)), 0.2)
        gamma, beta = self.film(e)[:, :, None, None].chunk(2, 1)
        return F.leaky_relu(self.n2(self.conv2(x)) * (1 + gamma) + beta, 0.2)


class Generator(nn.Module):
    """G(x, c) = x + delta(x, c) for x in [-1, 1], (N, 3, 64, 64), and c the (cos, sin) hue vector (N, 2).

    The output is not clamped during training (an out-of-range penalty is used instead), because
    clamping would cut the gradient for saturated source pixels. The last conv is zero-initialised,
    so an untrained generator returns its input.
    """

    def __init__(self, ch=(32, 64, 128, 256, 256), cond_dim: int = 128):
        super().__init__()
        self.cond = nn.Sequential(nn.Linear(2, cond_dim), nn.SiLU(), nn.Linear(cond_dim, cond_dim), nn.SiLU())
        self.enc = nn.ModuleList([EncBlock(3, ch[0], 1)] + [EncBlock(ch[i], ch[i + 1], 2) for i in range(len(ch) - 2)])
        self.mid = FiLMBlock(ch[-2], ch[-1], cond_dim)
        self.mid_down = nn.Conv2d(ch[-2], ch[-2], 3, 2, 1)
        self.dec = nn.ModuleList()
        cin = ch[-1]
        for skip in reversed(ch[:-1]):
            self.dec.append(FiLMBlock(cin + skip, skip, cond_dim))
            cin = skip
        self.out = nn.Conv2d(ch[0], 3, 3, 1, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def delta(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        e = self.cond(c)
        skips = []
        h = x
        for blk in self.enc:
            h = blk(h)
            skips.append(h)
        h = self.mid(self.mid_down(h), e)
        for blk, s in zip(self.dec, reversed(skips)):
            h = F.interpolate(h, scale_factor=2, mode="nearest")
            h = blk(torch.cat([h, s], 1), e)
        return self.out(h)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return x + self.delta(x, c)
