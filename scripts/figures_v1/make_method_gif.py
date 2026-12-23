"""Animated explanation of the training method, written to docs/assets/v1/method.gif.

Usage: python scripts/figures_v1/make_method_gif.py [runs/sel_l2_s0] [--frames=<folder>]
--frames also writes every frame as PNG to the given folder, for checking.

One test image (a capsule, blue requested) is followed through every step. All images and numbers
come from the given L2 run: the EMA generator and the discriminator of best.pt, its snapshots, and
its log. Each step is shown in two frames, first the inputs and then the result.
"""

import colorsys
import io
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

from condinv.conditions import chroma_loss, erode, hue_chroma_vector, mean_chroma, pixel_hue_loss
from condinv.data import N_HUES, ShapesData, hue_vector, to_float
from condinv.discriminator import Discriminator
from condinv.models import Generator
from condinv.train import Config, noisy_channel

ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
FRAMES_DIR = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--frames=")), None)
RUN = Path(ARGS[0] if ARGS else "runs/sel_l2_s0")
OUT = Path("docs/assets/v1/method.gif")
W, H, DPI = 16, 9, 110  # 1760 x 990 pixels

# one colour per variable, used for frames, lines and markers (labels always in ink)
INK, INK2, GRID, FAINT = "#191919", "#666666", "#e5e5e5", "#9c9c9c"
C_X = INK          # source x and other real red images
C_Y = "#257de0"    # generator output y
C_D = "#f47230"    # discriminator
C_BACK = "#00b894"  # round trip x_back
C_PATH = "#f2a600"  # second-hue path
C_NOISY = "#ee7fac"  # noisy output
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 14, "text.color": INK,
                     "axes.labelcolor": INK, "axes.edgecolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.titlesize": 15})

dev = torch.device("cuda")
cfg = Config(**{k: v for k, v in json.load(open(RUN / "config.json")).items() if k in Config.__dataclass_fields__})
best = torch.load(RUN / "best.pt", map_location=dev, weights_only=False)
G = Generator().to(dev).eval()
G.load_state_dict(best["G_ema"])
D = Discriminator(cond_head_sn=cfg.cond_head_sn).to(dev).eval()
D.load_state_dict(best["D"])
table = torch.from_numpy(hue_vector(np.arange(N_HUES))).to(dev)

ds = ShapesData("test")
TID = ds.tids[410]  # capsule
C_IDX, B_IDX = 7, 4  # requested hue (blue) and second hue of the path loss (green)
HUE_NAMES = ["red", "orange", "yellow", "lime", "green", "cyan", "azure", "blue", "violet", "magenta"]


def t(img_u8):
    return torch.from_numpy(to_float(img_u8)).permute(0, 3, 1, 2).to(dev)


def u8(x):
    return ((x.clamp(-1, 1).permute(0, 2, 3, 1) + 1) * 127.5).round().byte().cpu().numpy()


def gl(a, b):
    """Per-pixel absolute difference in grey levels, averaged over RGB."""
    return ((a - b).abs().mean(1) * 127.5).cpu().numpy()


# ---- the worked example, computed once ----
gen = torch.Generator(device=dev).manual_seed(0)
x = t(ds.source([TID]))
core = torch.from_numpy(ds.mask_core([TID])).to(dev)
ecore = erode(core)
c = table[[C_IDX]]
red = table[[0]]
with torch.no_grad():
    y_raw = G(x, c)
    y = y_raw.clamp(-1, 1)
    y_noisy = noisy_channel(y_raw, cfg.loop_noise, gen)
    x_back = G(y_noisy, red)
    direct = G(x, table[[B_IDX]])
    two = G(y_noisy, table[[B_IDX]])
    ident = G(x, red)
    loss = {
        "hue": cfg.alpha * pixel_hue_loss(y, ecore, c).item(),
        "chroma": cfg.chroma_weight * chroma_loss(mean_chroma(y, core), mean_chroma(x, core)).item(),
        "change": cfg.gamma * (y_raw - x).abs().mean().item(),
        "range": cfg.range_weight * torch.relu(y_raw.abs() - 1).mean().item(),
        "cycle": cfg.cyc_weight * (x_back - x).abs().mean().item(),
        "path": cfg.path_weight * (two - direct).abs().mean().item(),
        "adversarial": cfg.adv_weight * F.softplus(-D(x_back.clamp(-1, 1))[0]).mean().item(),
    }
    # discriminator scores on 128 test tuples; requested hues for the round trips are random
    rng = np.random.default_rng(1)
    tids = ds.tids[rng.choice(len(ds.tids), 128, replace=False)]
    xs = t(ds.source(tids))
    hs = torch.from_numpy(rng.integers(1, N_HUES, len(tids))).to(dev)
    back_b = G(noisy_channel(G(xs, table[hs]), cfg.loop_noise, gen), table[torch.zeros_like(hs)])
    d_scores = {
        "real red\nsources": D(xs)[0].cpu().numpy(),
        "identity\nG(x, red)": D(G(xs, table[torch.zeros_like(hs)]).clamp(-1, 1))[0].cpu().numpy(),
        "round trips\nx_back": D(back_b.clamp(-1, 1))[0].cpu().numpy(),
        "real images of\nother hues": D(t(ds.image(tids, hs.cpu().numpy())))[0].cpu().numpy(),
    }
    snaps = {}
    for it in (3000, 12000):
        Gs = Generator().to(dev).eval()
        Gs.load_state_dict(torch.load(RUN / f"ckpt_{it}.pt", map_location=dev, weights_only=False)["G_ema"])
        snaps[it] = u8(Gs(x, c))[0]
    snaps[best["iter"]] = u8(y)[0]

X, Y, YN, XB = u8(x)[0], u8(y)[0], u8(y_noisy)[0], u8(x_back)[0]
DIRECT, TWO, IDENT = u8(direct)[0], u8(two)[0], u8(ident)[0]
TARGET = ds.image(TID, C_IDX)
change_map = gl(y, x)[0]
cyc_map = gl(x_back, x)[0]
path_map = gl(two, direct)[0]
err_map = gl(y, t(TARGET[None]))[0]
core_np, ecore_np = core[0].cpu().numpy(), ecore[0].cpu().numpy()
log = [json.loads(l) for l in open(RUN / "log.jsonl")]
sel_iter = best["iter"]
stop_iter = log[-1]["iter"]
DIFF_MAX = 40  # shared colour scale (grey levels) for every difference map


def hues_of(img_u8, mask):
    v = hue_chroma_vector(t(img_u8[None]))[0].cpu().numpy()
    chroma = np.hypot(v[0], v[1])[mask]
    ang = (np.degrees(np.arctan2(v[1], v[0])) % 360)[mask]
    return ang, chroma


ys_, xs_ = np.nonzero(core_np)
_half = (max(np.ptp(ys_), np.ptp(xs_)) + 1) // 2 + 4
_cy = int(np.clip((ys_.min() + ys_.max()) // 2, _half, 64 - _half))
_cx = int(np.clip((xs_.min() + xs_.max()) // 2, _half, 64 - _half))


def crop(img):
    """Square window around the object with a 4 px margin."""
    return img[_cy - _half:_cy + _half, _cx - _half:_cx + _half]


def hue_rgb(h):
    return colorsys.hsv_to_rgb(h, 1, 1)


# ---- drawing helpers (figure-fraction coordinates) ----
STEPS = ["inputs", "generator", "colour meter", "keep the rest", "round trip", "second hue",
         "discriminator", "total loss", "stopping", "result"]
IW = 0.105  # image width as a fraction of the figure width
IH = IW * W / H


def new_frame(step, title, subtitle):
    fig = plt.figure(figsize=(W, H), dpi=DPI, facecolor="white")
    fig.text(0.03, 0.955, "condinv-gan: how the generator is trained", fontsize=15, color=INK2, va="center")
    # step tracker
    x0, w = 0.03, 0.0915
    for i, name in enumerate(STEPS):
        done, cur = i < step, i == step
        box = FancyBboxPatch((x0 + i * (w + 0.003), 0.885), w, 0.04, boxstyle="round,pad=0,rounding_size=0.008",
                             transform=fig.transFigure, fc=INK if cur else "white",
                             ec=INK if (cur or done) else GRID, lw=1.5)
        fig.patches.append(box)
        fig.text(x0 + i * (w + 0.003) + w / 2, 0.905, f"{i + 1} {name}", ha="center", va="center", fontsize=12,
                 color="white" if cur else (INK if done else FAINT))
    if title:
        fig.text(0.03, 0.82, title, fontsize=24, va="center", weight="bold")
    if subtitle:
        fig.text(0.03, 0.775, subtitle, fontsize=15, va="center", color=INK2)
    return fig


def image(fig, cx, cy, img, label, color, sub=None, contour=None, scale=1.0, crossed=False, dashed=False):
    w, h = IW * scale, IH * scale
    ax = fig.add_axes([cx - w / 2, cy - h / 2, w, h])
    if img is None:
        ax.set_facecolor("#f7f7f7")
        ax.text(0.5, 0.5, "?", fontsize=40, color=FAINT, ha="center", va="center", transform=ax.transAxes)
    else:
        ax.imshow(img, interpolation="nearest")
        if contour is not None:
            ax.contour(contour, levels=[0.5], colors="white", linewidths=1.6)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_edgecolor(color)
        s.set_linewidth(4)
        s.set_linestyle("--" if dashed else "-")
    if crossed:
        ax.plot([0, 1], [0, 1], color=C_D, lw=4, transform=ax.transAxes)
        ax.plot([0, 1], [1, 0], color=C_D, lw=4, transform=ax.transAxes)
    fig.text(cx, cy - h / 2 - 0.022, label, ha="center", va="top", fontsize=15)
    if sub:
        fig.text(cx, cy - h / 2 - 0.058, sub, ha="center", va="top", fontsize=12.5, color=INK2)
    return ax


def heat(fig, cx, cy, arr, label, sub=None, scale=1.0, cbar=True, vmax=DIFF_MAX):
    w, h = IW * scale, IH * scale
    ax = fig.add_axes([cx - w / 2, cy - h / 2, w, h])
    im = ax.imshow(arr, cmap="Greys", vmin=0, vmax=vmax, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_edgecolor(INK2)
        s.set_linewidth(1)
    if cbar:
        cax = fig.add_axes([cx + w / 2 + 0.006, cy - h / 2, 0.007, h])
        cb = fig.colorbar(im, cax=cax, ticks=[0, vmax / 2, vmax])
        cb.ax.set_yticklabels(["0", f"{vmax / 2:g}", f"{vmax:g}"])
        cb.ax.tick_params(labelsize=11)
        cb.outline.set_visible(False)
    fig.text(cx, cy - h / 2 - 0.022, label, ha="center", va="top", fontsize=15)
    if sub:
        fig.text(cx, cy - h / 2 - 0.058, sub, ha="center", va="top", fontsize=12.5, color=INK2)
    return ax


def op(fig, cx, cy, text, color, fill, dashed=False, w=0.11, h=0.075):
    fig.patches.append(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.012",
                                      transform=fig.transFigure, fc=fill, ec=color, lw=2,
                                      ls="--" if dashed else "-"))
    fig.text(cx, cy, text, ha="center", va="center", fontsize=15)


def arrow(fig, p, q, text=None, color=INK2):
    fig.patches.append(FancyArrowPatch(p, q, transform=fig.transFigure, arrowstyle="-|>", mutation_scale=22,
                                       lw=2, color=color))
    if text:
        fig.text((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + 0.02, text, ha="center", va="bottom", fontsize=12.5,
                 color=INK2)


def note(fig, text, y=0.1):
    fig.text(0.03, y, text, fontsize=15, va="center", color=INK)


def plot_axes(fig, rect, title):
    ax = fig.add_axes(rect)
    ax.set_title(title, loc="left", fontsize=15, pad=10)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    return ax


def to_frame(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=DPI, facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


# ---- the steps; each returns a figure for stage 0 (inputs) or 1 (result) ----
ROW = 0.5  # vertical centre of the image row


def s_intro(_):
    fig = new_frame(-1, "Recolour the object, with real images of one colour only",
                    "3D Shapes: every object exists in 10 hues, but training may use the red ones only")
    image(fig, 0.12, ROW, X, "source x", C_X, "real, red object")
    op(fig, 0.27, ROW, "requested\nhue c", INK2, "white", w=0.085, h=0.1)
    fig.patches.append(FancyBboxPatch((0.25, ROW - 0.21), 0.04, 0.07, transform=fig.transFigure,
                                      boxstyle="round,pad=0,rounding_size=0.006", fc=hue_rgb(C_IDX / 10), ec="none"))
    fig.text(0.27, ROW - 0.245, "blue (c = 0.7)", ha="center", va="top", fontsize=12.5, color=INK2)
    arrow(fig, (0.18, ROW), (0.225, ROW))
    arrow(fig, (0.315, ROW), (0.385, ROW))
    image(fig, 0.44, ROW, None, "generated y", C_Y, "same scene, blue object", dashed=True)
    image(fig, 0.63, ROW, TARGET, "real blue image", FAINT, "for evaluation only")
    ax = plot_axes(fig, [0.74, 0.36, 0.23, 0.22], "")
    ax.axis("off")
    ax.text(0, 1, "Analogy with KE-GAN\n\nred object  =  intact plate\nrequested hue  =  damage condition\n"
            "hue meter  =  TOF / PCC measurement", va="top", fontsize=14, linespacing=1.6)
    note(fig, f"Example used in every step: one test image, blue requested. Model: L2, seed 0, checkpoint "
              f"{sel_iter // 1000}k (EMA generator).")
    return fig


def s_inputs(stage):
    fig = new_frame(0, "1  Inputs", "a real source image and a requested hue; no image of the requested hue")
    image(fig, 0.12, ROW, X, "source x", C_X, "real image, red object")
    if stage:
        op(fig, 0.29, ROW, "c = 0.7\n(blue)", INK2, "white", w=0.085, h=0.1)
        fig.patches.append(FancyBboxPatch((0.27, ROW - 0.19), 0.04, 0.06, transform=fig.transFigure,
                                          boxstyle="round,pad=0,rounding_size=0.006", fc=hue_rgb(0.7), ec="none"))
        ax = plot_axes(fig, [0.45, 0.42, 0.5, 0.12], "")
        hh = np.linspace(0, 1, 361)
        ax.imshow(np.array([[hue_rgb(h) for h in hh]]), aspect="auto", extent=(0, 360, 0, 1))
        ax.set_yticks([])
        ax.set_xticks(np.arange(10) * 36, [f"{k / 10:.1f}" for k in range(10)])
        ax.set_xlabel("hue (the dataset has 10 values, 0.0 to 0.9)")
        for k, lab in ((0, "source: the only\nreal training images"), (C_IDX, "requested c")):
            ax.annotate(lab, (k * 36, 1), (k * 36, 1.9), ha="center", fontsize=13, xycoords="data",
                        arrowprops=dict(arrowstyle="-|>", color=INK), annotation_clip=False)
        note(fig, "During training, c is drawn at random: one of the 9 other hues (75%) or red itself (25%, "
                  "identity requests).")
    return fig


def s_generator(stage):
    fig = new_frame(1, "2  Generator", "y = G(x, c): a U-Net whose layers are modulated by c (FiLM)")
    image(fig, 0.12, ROW, X, "source x", C_X)
    arrow(fig, (0.18, ROW), (0.235, ROW))
    op(fig, 0.29, ROW, "G(x, c)", C_Y, "#e8f1fc")
    fig.patches.append(FancyBboxPatch((0.272, ROW - 0.12), 0.036, 0.05, transform=fig.transFigure,
                                      boxstyle="round,pad=0,rounding_size=0.006", fc=hue_rgb(0.7), ec="none"))
    fig.text(0.29, ROW - 0.135, "c", ha="center", va="top", fontsize=13, color=INK2)
    arrow(fig, (0.345, ROW), (0.4, ROW))
    image(fig, 0.46, ROW, Y if stage else None, "output y", C_Y, "clipped to the valid range", dashed=not stage)
    if stage:
        image(fig, 0.66, ROW, X, "x", C_X, scale=0.7)
        image(fig, 0.78, ROW, Y, "y", C_Y, scale=0.7)
        heat(fig, 0.9, ROW, change_map, "|y - x|", "grey levels", scale=0.7, vmax=160)
        note(fig, "At the start of training G returns x unchanged. The losses in steps 3 to 7 decide what "
                  "it learns to change.")
    return fig


def s_meter(stage):
    fig = new_frame(2, "3  Colour meter (fixed, not trained)", "the knowledge term: measured hue of y must equal c")
    image(fig, 0.12, ROW, Y, "output y", C_Y, "white line: object mask", contour=ecore_np)
    arrow(fig, (0.18, ROW), (0.235, ROW))
    op(fig, 0.3, ROW, "hue of each\nobject pixel", INK2, "#f2f2f2", dashed=True, w=0.11, h=0.1)
    if stage:
        ax = plot_axes(fig, [0.42, 0.3, 0.53, 0.38], "hue of the object pixels, weighted by chroma")
        bins = np.arange(0, 361, 6)
        for img, col, lab in ((X, C_X, "source x"), (Y, C_Y, "output y")):
            ang, w = hues_of(img, ecore_np)
            hist, _ = np.histogram(ang, bins=bins, weights=w)
            hist = hist / hist.sum()
            ax.stairs(hist, bins, color=col, lw=2.5, fill=col == C_Y, alpha=0.9 if col == C_Y else 1,
                      label=lab)
        ax.axvline(C_IDX * 36, color=INK, ls="--", lw=1.5)
        ax.text(C_IDX * 36 + 4, ax.get_ylim()[1] * 0.92, "requested c", fontsize=13)
        ax.set_xlim(0, 360)
        ax.set_xticks(np.arange(0, 361, 36), [f"{k / 10:.1f}" for k in range(11)])
        ax.set_xlabel("hue")
        ax.set_ylabel("fraction")
        ax.grid(axis="y", color=GRID)
        ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.12, 1), fontsize=13)
        note(fig, f"hue loss = chroma-weighted mean of 1 - cos(pixel hue - c) = {loss['hue']:.4f} for this "
                  "image. The meter is a formula; it has no weights.")
    return fig


def s_rest(stage):
    fig = new_frame(3, "4  Keep everything else", "change penalty, chroma loss, identity loss, range penalty")
    image(fig, 0.12, ROW, X, "source x", C_X)
    image(fig, 0.3, ROW, Y, "output y", C_Y)
    if stage:
        heat(fig, 0.48, ROW, change_map, "|y - x|", "grey levels", vmax=160)
        image(fig, 0.7, ROW, IDENT, "G(x, red)", C_Y, "identity request")
        heat(fig, 0.86, ROW, gl(ident, x)[0], "|G(x, red) - x|", "grey levels", vmax=160)
        obj = change_map[core_np].mean()
        rest = change_map[~core_np].mean()
        note(fig, f"Mean change: {obj:.0f} grey levels on the object, {rest:.1f} elsewhere. Mean object chroma "
                  "must stay that of x, and a red request must return x.")
    return fig


def s_roundtrip(stage):
    fig = new_frame(4, "5  Round trip back to red", "x_back = G(clip(y) + noise, red) must equal x")
    image(fig, 0.08, ROW + 0.03, Y, "output y", C_Y)
    arrow(fig, (0.135, ROW + 0.03), (0.2, ROW + 0.03))
    fig.text(0.1675, ROW + 0.05, "clip +\nnoise", ha="center", va="bottom", fontsize=12.5, color=INK2)
    image(fig, 0.26, ROW + 0.03, YN, "noisy y", C_NOISY, "noise σ = 0.05 (6 grey levels)")
    arrow(fig, (0.315, ROW + 0.03), (0.355, ROW + 0.03))
    op(fig, 0.41, ROW + 0.03, "G(noisy y, red)", C_Y, "#e8f1fc")
    arrow(fig, (0.465, ROW + 0.03), (0.505, ROW + 0.03))
    image(fig, 0.565, ROW + 0.03, XB if stage else None, "x_back", C_BACK, dashed=not stage)
    if stage:
        image(fig, 0.71, ROW + 0.03, X, "source x", C_X)
        heat(fig, 0.86, ROW + 0.03, cyc_map, "|x_back - x|", "grey levels")
        note(fig, f"cycle loss = mean |x_back - x| = {loss['cycle'] * 127.5:.1f} grey levels. The noise stops G "
                  "from hiding the red colour in y and reading it back.")
    return fig


def s_path(stage):
    fig = new_frame(5, "6  Second hue", "going on from the noisy y to another hue b must give the same as going there "
                                       "directly")
    y1, y2 = ROW + 0.12, ROW - 0.17
    s = 0.75
    image(fig, 0.1, y1, YN, "noisy y", C_NOISY, scale=s)
    arrow(fig, (0.145, y1), (0.2, y1))
    op(fig, 0.255, y1, "G(noisy y, b)", C_Y, "#e8f1fc", h=0.065)
    image(fig, 0.1, y2, X, "source x", C_X, scale=s)
    arrow(fig, (0.145, y2), (0.2, y2))
    op(fig, 0.255, y2, "G(x, b)", C_Y, "#e8f1fc", h=0.065)
    fig.text(0.255, y2 - 0.055, "no gradient", ha="center", va="top", fontsize=12.5, color=INK2)
    fig.patches.append(FancyBboxPatch((0.236, ROW - 0.035), 0.04, 0.05, transform=fig.transFigure,
                                      boxstyle="round,pad=0,rounding_size=0.006", fc=hue_rgb(B_IDX / 10), ec="none"))
    fig.text(0.29, ROW - 0.01, "b = 0.4 (green)", va="center", fontsize=12.5, color=INK2)
    arrow(fig, (0.31, y1), (0.365, y1))
    arrow(fig, (0.31, y2), (0.365, y2))
    image(fig, 0.42, y1, TWO if stage else None, "G(noisy y, b)", C_PATH, scale=s, dashed=not stage)
    image(fig, 0.42, y2, DIRECT if stage else None, "G(x, b)", C_PATH, scale=s, dashed=not stage)
    if stage:
        heat(fig, 0.62, ROW - 0.02, path_map, "|G(noisy y, b) - G(x, b)|", "grey levels", scale=1.2)
        note(fig, f"path loss = {loss['path'] * 127.5:.1f} grey levels. Every route through the hues should end "
                  "in the same image.")
    return fig


def s_disc(stage):
    fig = new_frame(6, "7  Discriminator sees only red images", "so 'red means real' cannot work against the "
                                                                "recolouring")
    s = 0.62
    image(fig, 0.08, ROW + 0.14, X, "real x", C_X, scale=s)
    image(fig, 0.08, ROW - 0.15, XB, "x_back", C_BACK, scale=s)
    image(fig, 0.19, ROW - 0.15, IDENT, "G(x, red)", C_Y, scale=s)
    image(fig, 0.33, ROW + 0.16, Y, "y (blue)", C_Y, "never shown to D", scale=0.5, crossed=True)
    arrow(fig, (0.12, ROW + 0.12), (0.28, ROW - 0.01))
    arrow(fig, (0.235, ROW - 0.13), (0.28, ROW - 0.06))
    op(fig, 0.32, ROW - 0.035, "D", C_D, "#fdeee6", w=0.07, h=0.08)
    fig.text(0.32, ROW - 0.09, "real or\ngenerated?", ha="center", va="top", fontsize=12.5, color=INK2)
    if stage:
        ax = plot_axes(fig, [0.45, 0.25, 0.5, 0.44], "D score on 128 test images (higher = judged real)")
        cols = [C_X, C_Y, C_BACK, FAINT]
        for i, ((lab, v), col) in enumerate(zip(d_scores.items(), cols)):
            jit = np.random.default_rng(i).uniform(-0.25, 0.25, len(v))
            ax.scatter(i + jit, v, s=22, color=col, alpha=0.7, edgecolor="none")
            ax.plot([i - 0.3, i + 0.3], [np.median(v)] * 2, color=INK, lw=2.5)
        ax.set_xticks(range(4), list(d_scores))
        ax.get_xticklabels()[3].set_color(FAINT)
        ax.grid(axis="y", color=GRID)
        ax.set_ylabel("realism logit")
        ax.text(3, ax.get_ylim()[1], "not used in\ntraining", ha="center", va="top", fontsize=12, color=INK2)
        note(fig, f"Adversarial loss 0.1 x softplus(-D(x_back)) = {loss['adversarial']:.3f}. D's gradient reaches "
                  "y only through the second generator pass.")
    return fig


def s_total(stage):
    fig = new_frame(7, "8  Total generator loss", "the weighted sum, for this image (training units, images in [-1, 1])")
    names = ["hue", "chroma", "change", "range", "cycle", "path", "adversarial"]
    descr = ["colour meter (3)", "chroma (4)", "change x 0.3 (4)", "range (4)", "round trip (5)", "second hue (6)",
             "discriminator x 0.1 (7)"]
    vals = np.array([loss[k] for k in names])
    ax = plot_axes(fig, [0.24, 0.17, 0.5, 0.53], "")
    shown = vals if stage else np.zeros_like(vals)
    ax.barh(range(len(names))[::-1], shown, color=C_Y, height=0.6)
    ax.set_yticks(range(len(names))[::-1], descr)
    ax.set_xlim(0, vals.max() * 1.25)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, labelsize=14)
    if stage:
        for i, v in enumerate(vals):
            ax.text(v + vals.max() * 0.015, len(names) - 1 - i, f"{v:.4f}", va="center", fontsize=13)
        fig.text(0.78, 0.5, f"sum = {vals.sum():.3f}", fontsize=20, va="center")
        note(fig, "One optimiser step on this sum, then one step of D on real red images against x_back and "
                  "G(x, red). No real blue image is used.")
    return fig


def s_stop(stage):
    fig = new_frame(8, "9  When to stop", "keep the checkpoint with the lowest hue loss on the whole object, measured "
                                          "on validation images")
    its = np.array([r["iter"] for r in log]) / 1000
    m = its >= 2
    cond = np.array([r["val_cond_loss"] for r in log])
    obj = np.array([r["val_tgt_obj_mae"] for r in log])
    xs = [0.09, 0.2, 0.31]
    for xx, it in zip(xs, (3000, sel_iter, stop_iter)):
        lab = {3000: "3k", sel_iter: f"{sel_iter // 1000}k selected", stop_iter: f"{stop_iter // 1000}k stop"}[it]
        image(fig, xx, ROW, crop(snaps[it]) if (stage or it == 3000) else None, lab, C_Y, scale=0.85,
              dashed=not (stage or it == 3000))
    fig.text(0.2, ROW - 0.17, "object, enlarged", ha="center", va="top", fontsize=12.5, color=INK2)
    ax1 = plot_axes(fig, [0.45, 0.5, 0.5, 0.2], "whole-object hue loss (no target images)")
    ax1.plot(its[m], cond[m], color=C_Y, lw=2.5)
    ax2 = plot_axes(fig, [0.45, 0.22, 0.5, 0.2], "object error against the real image (evaluation only)")
    ax2.plot(its[m], obj[m], color=FAINT, lw=2.5)
    ax2.set_xlabel("iteration (thousands)")
    for ax in (ax1, ax2):
        ax.grid(axis="y", color=GRID)
        ax.set_xlim(2, its.max() + 0.5)
        if stage:
            ax.axvline(sel_iter / 1000, color=INK, ls="--", lw=1.5)
            ax.axvline(stop_iter / 1000, color=INK2, ls=":", lw=1.5)
    ax1.set_xticklabels([])
    ax2.set_ylabel("grey levels")
    if stage:
        ax1.text(sel_iter / 1000 + 0.15, ax1.get_ylim()[1] * 0.95, "selected", fontsize=13, va="top")
        ax1.text(stop_iter / 1000 - 0.15, ax1.get_ylim()[1] * 0.95, "stop", fontsize=13, va="top", ha="right")
        note(fig, "Training stops after 5 evaluations without a lower value. Later, the 1 px object border drifts "
                  "back to red.")
    return fig


def s_result(stage):
    fig = new_frame(9, "10  Result", "the selected generator against the real blue image, which training never saw")
    image(fig, 0.12, ROW, X, "source x", C_X)
    arrow(fig, (0.18, ROW), (0.235, ROW), "G(x, c)")
    image(fig, 0.3, ROW, Y, "output y", C_Y, f"checkpoint {sel_iter // 1000}k")
    if stage:
        image(fig, 0.48, ROW, TARGET, "real blue image", FAINT, "evaluation only")
        heat(fig, 0.66, ROW, err_map, "|y - real|", "grey levels")
        res = json.load(open("outputs/test_eval.json")) if Path("outputs/test_eval.json").exists() else []
        ax = plot_axes(fig, [0.8, 0.3, 0.16, 0.38], "object MAE, test split")
        for i, (meth, col) in enumerate((("baseline", FAINT), ("L2", C_Y))):
            v = [r["val_tgt_obj_mae"] for r in res if r.get("method") == meth]
            ax.scatter([i] * len(v), v, s=70, color=col, edgecolor="white", lw=2, zorder=3)
        ax.set_xticks([0, 1], ["baseline", "L2"])
        ax.set_xlim(-0.6, 1.6)
        ax.grid(axis="y", color=GRID)
        ax.set_ylabel("grey levels")
        note(fig, f"Object error of this image: {err_map[core_np].mean():.1f} grey levels. Right: 3 seeds each, "
                  "checkpoints chosen by the rule in step 9.")
    return fig


def main():
    frames, durations = [], []
    frames.append(to_frame(s_intro(1)))
    durations.append(6500)
    for step in (s_inputs, s_generator, s_meter, s_rest, s_roundtrip, s_path, s_disc, s_total, s_stop, s_result):
        frames.append(to_frame(step(0)))
        durations.append(1600)
        frames.append(to_frame(step(1)))
        durations.append(6000)
    durations[-1] = 8000
    # one palette for all frames, from a mosaic of downscaled frames
    small = [f.resize((f.width // 4, f.height // 4), Image.Resampling.NEAREST) for f in frames]
    mosaic = Image.new("RGB", (small[0].width, small[0].height * len(small)))
    for i, f in enumerate(small):
        mosaic.paste(f, (0, i * f.height))
    pal = mosaic.quantize(colors=256, method=Image.Quantize.MEDIANCUT)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    q[0].save(OUT, save_all=True, append_images=q[1:], duration=durations, loop=0, optimize=True)
    print(OUT, f"{len(frames)} frames, {frames[0].size[0]} x {frames[0].size[1]} px, "
               f"{OUT.stat().st_size / 1e6:.1f} MB, {sum(durations) / 1000:.0f} s")
    if FRAMES_DIR:
        Path(FRAMES_DIR).mkdir(parents=True, exist_ok=True)
        for i, f in enumerate(frames):
            f.save(Path(FRAMES_DIR) / f"frame_{i:02d}.png")


if __name__ == "__main__":
    main()
