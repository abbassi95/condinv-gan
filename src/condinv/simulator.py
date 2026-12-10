"""Hand-written models of a legitimate hue change, applied to real images (prior for the discriminator).

All functions take images in [-1, 1], shape (N, 3, H, W), the `changed` object mask (N, H, W) and the
target hue in [0, 1) per sample. Only the mask and the hue definition are used, no target-hue data.

- "hsv":   replace the HSV hue of object pixels. Close to how the dataset is rendered, so this is a
           near-oracle reference rather than a realistic prior.
- "crude": replace the HSV hue and rescale V so that the luma Y of each pixel stays the same (clipped
           at V = 1). The hue is exact, but the real renders change brightness with hue (yellow is
           much brighter than red), so the appearance is wrong in a known way.
- "bleed": "crude" with the mask dilated by 3 px, so the recolouring spills onto floor and wall.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

KINDS = ("hsv", "crude", "bleed")

_LUMA = torch.tensor([0.299, 0.587, 0.114])


def hsv_to_rgb(h: torch.Tensor, s: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """HSV with all channels in [0, 1], each (N, H, W), to RGB (N, 3, H, W)."""
    out = []
    for n in (5, 3, 1):
        k = (n + 6 * h) % 6
        out.append(v - v * s * torch.clamp(torch.minimum(k, 4 - k), 0, 1))
    return torch.stack(out, 1)


def rgb_to_hsv(rgb: torch.Tensor):
    """(N, 3, H, W) RGB in [0, 1] to (h, s, v), each (N, H, W)."""
    r, g, b = rgb.unbind(1)
    mx, _ = rgb.max(1)
    mn, _ = rgb.min(1)
    c = mx - mn
    cd = torch.where(c > 0, c, torch.ones_like(c))
    sector = torch.where(mx == r, ((g - b) / cd) % 6, torch.where(mx == g, (b - r) / cd + 2, (r - g) / cd + 4))
    h = torch.where(c > 0, sector / 6, torch.zeros_like(c))
    s = torch.where(mx > 0, c / torch.where(mx > 0, mx, torch.ones_like(mx)), torch.zeros_like(mx))
    return h, s, mx


def luma(rgb: torch.Tensor) -> torch.Tensor:
    return torch.einsum("c,nchw->nhw", _LUMA.to(rgb), rgb)


def simulate(x: torch.Tensor, mask: torch.Tensor, target_hue: torch.Tensor, kind: str = "crude") -> torch.Tensor:
    """Recolour the object in x to target_hue with the given simulator. Returns images in [-1, 1]."""
    if kind not in KINDS:
        raise ValueError(kind)
    rgb = (x + 1) / 2
    m = mask.to(rgb.dtype)
    if kind == "bleed":
        m = F.max_pool2d(m[:, None], 7, stride=1, padding=3)[:, 0]
    h, s, v = rgb_to_hsv(rgb)
    h_t = target_hue.to(rgb)[:, None, None].expand_as(h)
    if kind != "hsv":
        unit = luma(hsv_to_rgb(h_t, s, torch.ones_like(v)))  # luma at V = 1, proportional to V
        v = torch.clamp(luma(rgb) / unit.clamp_min(1e-6), 0, 1)
    new = hsv_to_rgb(h_t, s, v)
    out = rgb * (1 - m[:, None]) + new * m[:, None]
    return out * 2 - 1
