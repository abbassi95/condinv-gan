"""Fixed condition measurements (object hue): a differentiable one for training, a median-based one for evaluation.

Both use the HSV hue definition of the dataset (object hue h in [0, 1), red = 0) and need the object
mask. Neither is trained.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from matplotlib.colors import rgb_to_hsv

from .data import N_HUES


def hue_chroma_vector(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Per-pixel C * (cos 2 pi h, sin 2 pi h) for images in [-1, 1], (N, 3, H, W) -> (N, 2, H, W).

    h is the HSV (hexcone) hue and C = max - min the chroma, so grey pixels contribute nothing.
    """
    rgb = (x + 1) / 2
    r, g, b = rgb.unbind(1)
    mx, _ = rgb.max(1)
    mn, _ = rgb.min(1)
    c = mx - mn
    cd = c + eps
    sector = torch.where(
        mx == r, ((g - b) / cd) % 6,
        torch.where(mx == g, (b - r) / cd + 2, (r - g) / cd + 4),
    )
    angle = sector * (math.pi / 3)
    return torch.stack([c * torch.cos(angle), c * torch.sin(angle)], 1)


def measure_hue(x: torch.Tensor, mask: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Training conditioner: chroma-weighted circular mean hue in the mask, as a unit vector (N, 2).

    mask is (N, H, W) bool or float. Differentiable with respect to x.
    """
    v = hue_chroma_vector(x)
    m = mask.to(v.dtype).unsqueeze(1)
    s = (v * m).sum((2, 3))
    return s / (s.norm(dim=1, keepdim=True) + eps)


def erode(mask: torch.Tensor, k: int = 1) -> torch.Tensor:
    """Square erosion by k pixels of an (N, H, W) mask; pixels outside the image count as outside."""
    m = mask.to(torch.float32).unsqueeze(1)
    outside = torch.nn.functional.pad(1 - m, (k, k, k, k), value=1.0)
    return (1 - torch.nn.functional.max_pool2d(outside, 2 * k + 1, 1)).squeeze(1) > 0.5


def pixel_hue_loss(x: torch.Tensor, mask: torch.Tensor, requested: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Chroma-weighted mean over the mask of the per-pixel 1 - cos(pixel hue - requested hue), per sample.

    Unlike condition_loss(measure_hue(...)), which compares only the mean hue vector, every coloured
    pixel has to have the requested hue, so an object split into two hues on either side of the
    target is penalised. Grey pixels have no weight; chroma_loss covers them. Use it with the object
    mask eroded by 1 px: on real val images it is about 0.001 there, but 0.016 to 0.036 on the full
    mask, because border pixels mix object and background colour.
    """
    v = hue_chroma_vector(x)
    m = mask.to(v.dtype)
    chroma = v.norm(dim=1)
    off = chroma - (v * requested[:, :, None, None]).sum(1)
    return (off * m).sum((1, 2)) / ((chroma * m).sum((1, 2)) + eps)


def mean_chroma(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean chroma (max - min of RGB in [0, 1]) of the pixels in the mask, per sample (N,).

    measure_hue keeps only the direction of the hue vector, so a dark or grey object with the right
    hue direction satisfies it. This gives the amount of colour, for a separate loss term.
    """
    rgb = (x + 1) / 2
    c = rgb.max(1)[0] - rgb.min(1)[0]
    m = mask.to(c.dtype)
    return (c * m).sum((1, 2)) / m.sum((1, 2)).clamp_min(1)


def chroma_loss(out_chroma: torch.Tensor, source_chroma: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    """Relative difference |C_out - C_src| / C_src of mean object chroma, per sample.

    Uses the assumption that the recoloured object is as saturated as the source. On real 3D Shapes
    val images the mean object chroma of every hue is within 3% of the red source.
    """
    return (out_chroma - source_chroma).abs() / (source_chroma + eps)


def condition_loss(measured: torch.Tensor, requested: torch.Tensor) -> torch.Tensor:
    """1 - cos of the angle between measured and requested hue vectors, per sample."""
    return 1 - (measured * requested).sum(1)


def vector_to_hue(v) -> np.ndarray:
    """Hue in [0, 1) from (cos, sin) vectors."""
    v = np.asarray(v)
    return (np.arctan2(v[..., 1], v[..., 0]) / (2 * np.pi)) % 1


def evaluate_hue(images_uint8: np.ndarray, mask: np.ndarray, s_min: float = 0.5, v_min: float = 0.2):
    """Evaluation conditioner: circular median of per-pixel HSV hue over saturated pixels in the mask.

    images_uint8 is (N, H, W, 3). Returns (hue in [0, 1), hue index snapped to the 10 values,
    fraction of mask pixels that passed the saturation/value filter). Not differentiable. The median
    and the pixel filter make it insensitive to a few strongly coloured pixels, which the
    chroma-weighted mean of the training conditioner is not.
    """
    hsv = rgb_to_hsv(images_uint8.astype(np.float64) / 255.0)
    n = len(images_uint8)
    hue = np.full(n, np.nan)
    frac = np.zeros(n)
    for i in range(n):
        m = mask[i]
        h, s, v = hsv[i, ..., 0][m], hsv[i, ..., 1][m], hsv[i, ..., 2][m]
        keep = (s >= s_min) & (v >= v_min)
        frac[i] = keep.mean() if m.any() else 0.0
        if keep.sum() == 0:
            continue
        h = h[keep]
        centre = np.angle(np.exp(2j * np.pi * h).mean()) / (2 * np.pi)
        offset = (h - centre + 0.5) % 1 - 0.5
        hue[i] = (centre + np.median(offset)) % 1
    idx = np.where(np.isnan(hue), -1, np.rint(np.nan_to_num(hue) * N_HUES).astype(int) % N_HUES)
    return hue, idx, frac


def circular_error(h1, h2) -> np.ndarray:
    """Signed difference h1 - h2 on the unit hue circle, in [-0.5, 0.5)."""
    return (np.asarray(h1) - np.asarray(h2) + 0.5) % 1 - 0.5
