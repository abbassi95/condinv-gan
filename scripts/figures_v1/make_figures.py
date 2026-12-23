"""Figures and GIFs for the README, written to docs/assets/v1/.

Usage:
  python scripts/figures_v1/make_figures.py sweep runs/<L2 run> runs/<baseline run>   hue_sweep.gif
  python scripts/figures_v1/make_figures.py training runs/<run with ckpt_every=600>      training.gif
  python scripts/figures_v1/make_figures.py selection runs/<run>                         selection.png
  python scripts/figures_v1/make_figures.py failures                                     failures.png
  python scripts/figures_v1/make_figures.py results outputs/test_eval.json              results.png

Images are from the test split. Each checkpoint is the EMA generator of best.pt, else final.pt or
last.pt, or the file given directly.
"""

import io
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from condinv.data import N_HUES, ShapesData, hue_vector, to_float
from condinv.models import Generator

OUT = Path("docs/assets/v1")
OUT.mkdir(parents=True, exist_ok=True)
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
C_L2, C_BASE = "#257de0", "#f47230"  # categorical slots 1 and 2 of the reference palette
plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.edgecolor": INK2, "font.family": "DejaVu Sans"})
dev = torch.device("cuda")
ds = ShapesData("test")
TIDS = ds.tids[[7, 410, 1500, 2900]]
table = torch.from_numpy(hue_vector(np.arange(N_HUES))).to(dev)
HUE_NAMES = ["red", "orange", "yellow", "lime", "green", "cyan", "azure", "blue", "violet", "magenta"]


def load_g(path):
    path = Path(path)
    if path.is_dir():
        path = next(path / f for f in ("best.pt", "final.pt", "last.pt") if (path / f).exists())
    G = Generator().to(dev).eval()
    G.load_state_dict(torch.load(path, map_location=dev, weights_only=False)["G_ema"])
    return G


def run_g(G, tids, hues):
    x = torch.from_numpy(to_float(ds.source(tids))).permute(0, 3, 1, 2).to(dev)
    with torch.no_grad():
        y = G(x, table[torch.as_tensor(hues, device=dev)]).clamp(-1, 1)
    return ((y.permute(0, 2, 3, 1) + 1) * 127.5).round().byte().cpu().numpy()


def fig_to_frame(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140, facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def save_gif(frames, name, ms):
    """One palette for all frames and no dithering, so pixels that are the same in two frames (the real
    images, labels) stay exactly the same in the GIF. A palette per frame redraws them every frame."""
    px = np.concatenate([np.asarray(f).reshape(-1, 3) for f in frames])
    px = px[np.random.default_rng(0).choice(len(px), min(len(px), 400_000), replace=False)]
    start = Image.fromarray(px[None]).quantize(colors=256, method=Image.Quantize.MEDIANCUT)
    centres = np.asarray(start.getpalette()[:768], np.float32).reshape(-1, 3)
    pxf = px.astype(np.float32)
    for _ in range(10):  # k-means refinement of the median-cut colours
        lab = np.concatenate([((pxf[a:a + 50000, None] - centres[None]) ** 2).sum(-1).argmin(1)
                              for a in range(0, len(pxf), 50000)])
        for c in range(len(centres)):
            if (lab == c).any():
                centres[c] = pxf[lab == c].mean(0)
    pal = Image.new("P", (1, 1))
    pal.putpalette(centres.round().clip(0, 255).astype(np.uint8).reshape(-1).tolist())
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    q[0].save(OUT / name, save_all=True, append_images=q[1:], duration=ms, loop=0, optimize=True)
    print(OUT / name, f"{(OUT / name).stat().st_size / 1e6:.1f} MB")


def grid_frame(rows, labels, title):
    """rows: list of lists of uint8 images (one row per label)."""
    n = len(rows[0])
    fig, ax = plt.subplots(len(rows), n, figsize=(1.35 * n + 0.9, 1.4 * len(rows) + 0.4))
    for r, (imgs, lab) in enumerate(zip(rows, labels)):
        for c, im in enumerate(imgs):
            a = ax[r, c]
            a.imshow(im, interpolation="nearest")
            a.set_xticks([])
            a.set_yticks([])
            for s in a.spines.values():
                s.set_visible(False)
        ax[r, 0].set_ylabel(lab, fontsize=9, rotation=0, ha="right", va="center")
    fig.suptitle(title, fontsize=11, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return fig_to_frame(fig)


def sweep(l2_run, base_run):
    G_l2, G_b = load_g(l2_run), load_g(base_run)
    frames = []
    for h in range(1, N_HUES):
        hues = [h] * len(TIDS)
        rows = [[ds.source(t) for t in TIDS], run_g(G_b, TIDS, hues), run_g(G_l2, TIDS, hues),
                [ds.image(t, h) for t in TIDS]]
        frames.append(grid_frame(rows, ["source", "baseline", "L2", "real target"],
                                 f"requested hue {h} ({HUE_NAMES[h]})"))
    save_gif(frames, "hue_sweep.gif", 900)


def training(run, label="L2, seed 0"):
    """One frame per epoch (600 iterations): two objects at all 9 requested hues, each above its real
    targets. Needs snapshots ckpt_<iter>.pt every 600 iterations (ckpt_every=600)."""
    run = Path(run)
    cks = sorted(run.glob("ckpt_*.pt"), key=lambda p: int(re.findall(r"\d+", p.name)[0]))
    tids = TIDS[[1, 2]]  # capsule and cube
    hues = list(range(1, N_HUES))
    real = [[ds.image(t, h) for h in hues] for t in tids]
    stop = (run / "selection.txt").read_text().strip() if (run / "selection.txt").exists() else ""
    frames = []
    for k, ck in enumerate(cks):
        it = int(re.findall(r"\d+", ck.name)[0])
        G = load_g(ck)
        fig, ax = plt.subplots(4, len(hues), figsize=(1.25 * len(hues) + 1.0, 6.0))
        for i, t in enumerate(tids):
            gen = run_g(G, [t] * len(hues), hues)
            for j in range(len(hues)):
                for r, im in ((2 * i, gen[j]), (2 * i + 1, real[i][j])):
                    a = ax[r, j]
                    a.imshow(im, interpolation="nearest")
                    a.set_xticks([])
                    a.set_yticks([])
                    for sp in a.spines.values():
                        sp.set_visible(False)
            ax[2 * i, 0].set_ylabel("generated", fontsize=9, rotation=0, ha="right", va="center")
            ax[2 * i + 1, 0].set_ylabel("real", fontsize=9, rotation=0, ha="right", va="center", color=INK2)
        for j, h in enumerate(hues):
            ax[0, j].set_title(HUE_NAMES[h], fontsize=9)
        title = f"{label}: epoch {it // 600} (iteration {it})"
        if k == len(cks) - 1 and stop:
            m = re.findall(r"\d+", stop)
            title += (f"\ntraining stopped here: no lower whole-object hue loss for {m[1]} evaluations; "
                      f"selected checkpoint: iteration {m[-1]}")
        fig.suptitle(title, fontsize=11, x=0.02, ha="left")
        # fixed margins: tight_layout depends on the title and would move the images between frames
        fig.subplots_adjust(left=0.07, right=0.995, bottom=0.01, top=0.83, wspace=0.06, hspace=0.04)
        frames.append(fig_to_frame(fig))
    durations = [600] * (len(frames) - 1) + [3000]
    save_gif(frames, "training.gif", durations)


def selection(run):
    run = Path(run)
    recs = [json.loads(l) for l in open(run / "log.jsonl")]
    recs = [r for r in recs if r["iter"] >= 2000]
    it = np.array([r["iter"] for r in recs]) / 1000
    cond = np.array([r["val_cond_loss"] for r in recs])
    obj = np.array([r["val_tgt_obj_mae"] for r in recs])
    sel = recs[-1].get("selected_iter") or recs[int(np.argmin(cond))]["iter"]
    fig, ax = plt.subplots(2, 1, figsize=(6.4, 4.4), sharex=True)
    for a, y, lab in ((ax[0], cond, "whole-object hue loss\n(no target images)"),
                      (ax[1], obj, "object MAE against real\ntarget (grey levels)")):
        a.plot(it, y, color=C_L2, lw=2)
        a.axvline(sel / 1000, color=INK2, lw=1, ls="--")
        a.set_ylabel(lab, fontsize=8)
        a.grid(axis="y", color=GRID, lw=0.8)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    ax[0].text(sel / 1000 + 0.2, ax[0].get_ylim()[1] * 0.92, f"selected: {sel // 1000}k", color=INK2, fontsize=8,
               va="top")
    ax[1].set_xlabel("iteration (thousands)")
    ax[1].set_xticks(np.arange(2, it.max() + 1, 2))
    fig.suptitle(f"Checkpoint selection, {run.name}: both curves are lowest at about the same point",
                 fontsize=10, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "selection.png", dpi=150, facecolor="white")
    print(OUT / "selection.png")


def failures():
    t = TIDS[:3]
    a = run_g(load_g("runs/l3_nonoise_s0"), t, [5] * 3)
    b = run_g(load_g("runs/b_fullmask_s1/ckpt_4000.pt"), t, [7] * 3)
    c = run_g(load_g("runs/v2_pixel_s1/ckpt_20000.pt"), t, [7] * 3)
    fig, ax = plt.subplots(3, 6, figsize=(9.2, 5.0))
    cols = [(a, [ds.image(x, 5) for x in t], "no noise in the loop (L3),\nrequested cyan"),
            (c, [ds.image(x, 7) for x in t], "baseline at 20k: red outline,\nrequested blue"),
            (b, [ds.image(x, 7) for x in t], "hue loss on the full mask:\ncolour spreads, requested blue")]
    for j, (gen, real, title) in enumerate(cols):
        for i in range(3):
            for k, im in enumerate((gen[i], real[i])):
                x = ax[i, 2 * j + k]
                x.imshow(im, interpolation="nearest")
                x.set_xticks([])
                x.set_yticks([])
                for s in x.spines.values():
                    s.set_visible(False)
        ax[0, 2 * j].set_title("generated", fontsize=8, color=INK2)
        ax[0, 2 * j + 1].set_title("real", fontsize=8, color=INK2)
        fig.text((2 * j + 1) / 6, 0.97, title, ha="center", va="top", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(OUT / "failures.png", dpi=150, facecolor="white")
    print(OUT / "failures.png")


def results(path):
    res = json.load(open(path))
    for r in res:
        r.setdefault("method", "L2" if "loop" in r["run"] else "baseline")
    metrics = [("val_tgt_obj_mae", "object MAE (lower is better)"), ("val_tgt_edge_mae", "edge MAE (lower is better)"),
               ("val_shading_corr", "shading correlation (higher is better)")]
    fig, ax = plt.subplots(1, 3, figsize=(9.6, 2.6))
    for a, (k, lab) in zip(ax, metrics):
        for row, (name, col) in enumerate((("baseline", C_BASE), ("L2", C_L2))):
            v = [r[k] for r in res if r["method"] == name]
            a.scatter(v, [row] * len(v), s=60, color=col, edgecolor="white", linewidth=2, zorder=3)
            a.plot([np.mean(v)] * 2, [row - 0.25, row + 0.25], color=INK, lw=1.5)
        a.set_yticks([0, 1], ["baseline", "L2"])
        a.set_ylim(-0.6, 1.6)
        a.set_title(lab, fontsize=9, loc="left")
        a.grid(axis="x", color=GRID, lw=0.8)
        for s in ("top", "right", "left"):
            a.spines[s].set_visible(False)
        a.tick_params(axis="y", length=0)
    fig.suptitle("Test split, checkpoint chosen without target images; one dot per seed, bar = mean",
                 fontsize=9, x=0.01, ha="left", color=INK2)
    fig.tight_layout()
    fig.savefig(OUT / "results.png", dpi=150, facecolor="white")
    print(OUT / "results.png")


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    {"sweep": sweep, "training": training, "selection": selection, "failures": failures, "results": results}[cmd](*args)
