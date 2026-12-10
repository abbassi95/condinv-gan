"""3D Shapes data: indexing, object masks, splits and paired access.

The condition is the object hue. A "tuple" is one combination of the five other factors
(floor hue, wall hue, scale, shape, orientation); every tuple exists at all 10 object hues,
which gives an exact paired target for any source image.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

FACTOR_NAMES = ("floor_hue", "wall_hue", "object_hue", "scale", "shape", "orientation")
FACTOR_SIZES = (10, 10, 10, 8, 4, 15)
N_IMAGES = int(np.prod(FACTOR_SIZES))  # 480000
N_HUES = 10
N_TUPLES = N_IMAGES // N_HUES  # 48000
_INNER = 8 * 4 * 15  # scale x shape x orientation = 480

# Thresholds on the per-pixel range (max - min over the 10 object hues, max over RGB).
# Background pixels have range 0-4, the antialiased object border 5-31, the object interior >32.
CORE_THRESHOLD = 32
CHANGED_THRESHOLD = 4
# All pixels with nonzero range lie within 3 px of the `changed` mask (checked on all 48000 tuples;
# 1824 pixels lie exactly 3 px away, so a margin of 2 is not enough).
BACKGROUND_MARGIN = 3

SOURCE_HUE = 0


def data_dir() -> Path:
    return Path(os.environ.get("CONDINV_DATA_DIR", Path(__file__).resolve().parents[2] / "data"))


def image_index(tid, hue):
    """Index into the 480000 images for tuple id(s) and object hue index(es)."""
    tid = np.asarray(tid)
    hue = np.asarray(hue)
    return (tid // _INNER) * (N_HUES * _INNER) + hue * _INNER + tid % _INNER


def tuple_of_index(idx):
    """Inverse of image_index: returns (tid, hue)."""
    idx = np.asarray(idx)
    block, rest = np.divmod(idx, N_HUES * _INNER)
    hue, inner = np.divmod(rest, _INNER)
    return block * _INNER + inner, hue


def factor_indices(idx):
    """Integer factor indices, shape (..., 6), for image index(es)."""
    idx = np.asarray(idx)
    out = []
    for size in reversed(FACTOR_SIZES):
        idx, r = np.divmod(idx, size)
        out.append(r)
    return np.stack(out[::-1], axis=-1)


def hue_vector(hue):
    """Object hue index(es) as (cos, sin) on the hue circle, shape (..., 2)."""
    angle = 2 * np.pi * np.asarray(hue, dtype=np.float64) / N_HUES
    return np.stack([np.cos(angle), np.sin(angle)], axis=-1).astype(np.float32)


def make_splits(seed: int = 0, fractions=(0.8, 0.1, 0.1)) -> dict[str, np.ndarray]:
    """Random split of the 48000 tuple ids into train/val/test (sorted id arrays)."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(N_TUPLES)
    n_train = int(round(fractions[0] * N_TUPLES))
    n_val = int(round(fractions[1] * N_TUPLES))
    return {
        "train": np.sort(perm[:n_train]),
        "val": np.sort(perm[n_train:n_train + n_val]),
        "test": np.sort(perm[n_train + n_val:]),
    }


def prepare(h5_path: Path, out_dir: Path, seed: int = 0, block: int = 120_000) -> dict:
    """Convert the HDF5 file to memory-mappable arrays and compute the range maps.

    Writes images.npy (480000, 64, 64, 3) uint8, ranges.npy (48000, 64, 64) uint8 and
    splits.npz. The block size is a multiple of both the HDF5 chunk (15000) and the
    10-hue group (4800), so every chunk is decompressed once.
    """
    import h5py

    out_dir.mkdir(parents=True, exist_ok=True)
    with h5py.File(h5_path, "r") as f:
        images, labels = f["images"], f["labels"]
        assert images.shape == (N_IMAGES, 64, 64, 3) and images.dtype == np.uint8
        # check that the stored labels follow the mixed-radix order assumed above
        lab = labels[:]
        expected = factor_indices(np.arange(N_IMAGES))
        for j, size in enumerate(FACTOR_SIZES):
            values = np.unique(lab[:, j])
            assert len(values) == size, FACTOR_NAMES[j]
            assert np.array_equal(np.searchsorted(values, lab[:, j]), expected[:, j]), FACTOR_NAMES[j]

        out_img = np.lib.format.open_memmap(out_dir / "images.npy", "w+", np.uint8, (N_IMAGES, 64, 64, 3))
        out_rng = np.lib.format.open_memmap(out_dir / "ranges.npy", "w+", np.uint8, (N_TUPLES, 64, 64))
        for start in range(0, N_IMAGES, block):
            x = images[start:start + block]
            out_img[start:start + block] = x
            g = x.reshape(-1, N_HUES, _INNER, 64, 64, 3)
            r = (g.max(1).astype(np.int16) - g.min(1)).max(-1).astype(np.uint8)
            t0 = start // N_HUES
            out_rng[t0:t0 + r.shape[0] * _INNER] = r.reshape(-1, 64, 64)
        out_img.flush()
        out_rng.flush()

    splits = make_splits(seed)
    np.savez(out_dir / "splits.npz", seed=seed, **splits)

    ranges = np.load(out_dir / "ranges.npy", mmap_mode="r")
    core = (ranges > CORE_THRESHOLD).reshape(N_TUPLES, -1).sum(1)
    changed = (ranges > CHANGED_THRESHOLD).reshape(N_TUPLES, -1).sum(1)
    return {
        "core_pixels_min": int(core.min()),
        "core_pixels_median": float(np.median(core)),
        "core_pixels_max": int(core.max()),
        "border_pixels_median": float(np.median(changed - core)),
        "range_hist_0_40": np.bincount(np.asarray(ranges).ravel(), minlength=256)[:41].tolist(),
    }


class ShapesData:
    """Read-only access to one split of the prepared data.

    Images are returned as uint8 (N, 64, 64, 3); use to_float for [-1, 1] float32.
    """

    def __init__(self, split: str = "train", root: Path | None = None, source_hue: int = SOURCE_HUE):
        root = Path(root) if root is not None else data_dir() / "processed"
        self.images = np.load(root / "images.npy", mmap_mode="r")
        self.ranges = np.load(root / "ranges.npy", mmap_mode="r")
        with np.load(root / "splits.npz") as s:
            self.tids = s[split]
        self.split = split
        self.source_hue = source_hue

    def __len__(self) -> int:
        return len(self.tids)

    def image(self, tid, hue) -> np.ndarray:
        idx = image_index(tid, hue)
        order = np.argsort(np.atleast_1d(idx), kind="stable")
        flat = np.atleast_1d(idx)
        out = np.empty((len(flat), 64, 64, 3), np.uint8)
        out[order] = self.images[flat[order]]  # sorted reads are much faster on a memmap
        return out.reshape(np.shape(idx) + (64, 64, 3))

    def source(self, tid) -> np.ndarray:
        return self.image(tid, np.full(np.shape(tid), self.source_hue))

    def mask_core(self, tid) -> np.ndarray:
        return np.asarray(self.ranges[np.asarray(tid)]) > CORE_THRESHOLD

    def mask_changed(self, tid) -> np.ndarray:
        return np.asarray(self.ranges[np.asarray(tid)]) > CHANGED_THRESHOLD

    def mask_background(self, tid) -> np.ndarray:
        """Pixels that are identical at all 10 object hues (outside `changed`, dilated by BACKGROUND_MARGIN px)."""
        return ~dilate(self.mask_changed(tid), BACKGROUND_MARGIN)


def dilate(mask: np.ndarray, k: int) -> np.ndarray:
    """Binary dilation with a (2k+1) x (2k+1) square over the last two axes (no wrap-around)."""
    h, w = mask.shape[-2:]
    padded = np.pad(mask, [(0, 0)] * (mask.ndim - 2) + [(k, k), (k, k)])
    out = np.zeros_like(mask)
    for dy in range(2 * k + 1):
        for dx in range(2 * k + 1):
            out |= padded[..., dy:dy + h, dx:dx + w]
    return out


def to_float(x: np.ndarray) -> np.ndarray:
    """uint8 HWC images to float32 in [-1, 1]."""
    return x.astype(np.float32) / 127.5 - 1.0
