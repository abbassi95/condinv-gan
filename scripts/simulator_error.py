"""Error of the three change simulators against the exact paired targets (test split).

Writes outputs/simulator_error.md and outputs/simulator_examples.png.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from condinv.conditions import evaluate_hue
from condinv.data import N_HUES, ShapesData, to_float
from condinv.simulator import KINDS, simulate


def to_tensor(x):
    return torch.from_numpy(to_float(x)).permute(0, 3, 1, 2)


def to_uint8(x):
    return ((x.permute(0, 2, 3, 1).clamp(-1, 1) + 1) * 127.5).round().byte().numpy()


ds = ShapesData("test")
tids = ds.tids
methods = ("no change",) + KINDS
rows = {m: {h: [] for h in range(1, N_HUES)} for m in methods}
batch = 800
for s in range(0, len(tids), batch):
    t = tids[s:s + batch]
    src = ds.source(t)
    core, changed, bg = ds.mask_core(t), ds.mask_changed(t), ds.mask_background(t)
    for h in range(1, N_HUES):
        gt = ds.image(t, np.full(len(t), h)).astype(np.float64)
        outs = {"no change": src}
        for k in KINDS:
            outs[k] = to_uint8(simulate(to_tensor(src), torch.from_numpy(changed), torch.full((len(t),), h / N_HUES), k))
        for m, o in outs.items():
            err = np.abs(o.astype(np.float64) - gt).mean(-1)  # (N, 64, 64), 0-255
            mse = ((o.astype(np.float64) - gt) ** 2).mean((1, 2, 3))
            _, idx, _ = evaluate_hue(o, core)
            rows[m][h].append(np.stack([
                err.mean((1, 2)),
                (err * core).sum((1, 2)) / core.sum((1, 2)),
                (err * bg).sum((1, 2)) / bg.sum((1, 2)),
                10 * np.log10(255 ** 2 / np.maximum(mse, 1e-10)),
                idx == h,
            ], 1))

lines = [
    "# Simulator error against paired targets",
    "",
    f"Test split, {len(tids)} tuples, source hue 0 to each of the 9 target hues.",
    "MAE in 8-bit grey levels (0-255), averaged over RGB. PSNR in dB, mean over images.",
    "Hue acc: evaluation conditioner returns the requested hue index.",
    "",
    "| method | MAE image | MAE object (core) | MAE background | PSNR | hue acc |",
    "|---|---|---|---|---|---|",
]
for m in methods:
    a = np.concatenate([np.concatenate(rows[m][h]) for h in rows[m]])
    lines.append(f"| {m} | {a[:, 0].mean():.2f} | {a[:, 1].mean():.1f} | {a[:, 2].mean():.2f} | {a[:, 3].mean():.1f} | {a[:, 4].mean():.3f} |")
lines += ["", "Object MAE per target hue:", "", "| method | " + " | ".join(f"h{h}" for h in range(1, N_HUES)) + " |",
          "|---|" + "---|" * (N_HUES - 1)]
for m in methods:
    vals = [np.concatenate(rows[m][h])[:, 1].mean() for h in range(1, N_HUES)]
    lines.append(f"| {m} | " + " | ".join(f"{v:.1f}" for v in vals) + " |")
open("outputs/simulator_error.md", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))

# example figure
t = tids[np.random.default_rng(0).choice(len(tids), 3, replace=False)]
src, changed = ds.source(t), ds.mask_changed(t)
show = [2, 4, 6]
fig, ax = plt.subplots(len(t) * len(show), 5, figsize=(6.5, 1.35 * len(t) * len(show)))
r = 0
for i in range(len(t)):
    for h in show:
        panels = [src[i], ds.image(t[i], h)]
        for k in KINDS:
            panels.append(to_uint8(simulate(to_tensor(src[i:i + 1]), torch.from_numpy(changed[i:i + 1]),
                                            torch.tensor([h / N_HUES]), k))[0])
        for j, p in enumerate(panels):
            ax[r, j].imshow(p)
            ax[r, j].set_xticks([])
            ax[r, j].set_yticks([])
        ax[r, 0].set_ylabel(f"t{t[i]}, h{h}", fontsize=7)
        r += 1
for j, c in enumerate(["source", "target (real)", "sim: hsv", "sim: crude", "sim: bleed"]):
    ax[0, j].set_title(c, fontsize=8)
fig.tight_layout()
fig.savefig("outputs/simulator_examples.png", dpi=110)
