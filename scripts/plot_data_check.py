"""Figure for checking masks and pairing: source, masks and the paired targets at all hues."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from condinv.data import N_HUES, ShapesData

ds = ShapesData("test")
tids = ds.tids[np.random.default_rng(0).choice(len(ds), 5, replace=False)]
cols = ["source (hue 0)", "core", "changed", "background"] + [f"hue {h}" for h in range(1, N_HUES)]
fig, ax = plt.subplots(len(tids), len(cols), figsize=(1.3 * len(cols), 1.4 * len(tids)))
for i, t in enumerate(tids):
    panels = [ds.source(t), ds.mask_core(t), ds.mask_changed(t), ds.mask_background(t)]
    panels += [ds.image(t, h) for h in range(1, N_HUES)]
    for j, p in enumerate(panels):
        ax[i, j].imshow(p, cmap="gray" if p.ndim == 2 else None, vmin=0, vmax=1 if p.ndim == 2 else None)
        ax[i, j].set_xticks([])
        ax[i, j].set_yticks([])
    ax[i, 0].set_ylabel(f"tuple {t}", fontsize=7)
for j, c in enumerate(cols):
    ax[0, j].set_title(c, fontsize=7)
fig.suptitle("3D Shapes, test split: object masks and paired targets", fontsize=9)
fig.tight_layout()
fig.savefig("outputs/data_check.png", dpi=110)
