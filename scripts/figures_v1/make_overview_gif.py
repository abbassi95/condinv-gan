"""Pipeline diagram of the four generator passes: docs/assets/v1/overview.gif and docs/assets/v1/overview.png.

Usage: python scripts/figures_v1/make_overview_gif.py [runs/sel_l2_s0] [--frames=<folder>]

The whole diagram is shown in every frame and nothing moves. The animation only darkens the arrows of
one pass at a time, in the order of generator_losses in train.py, and ends on the two green outputs.
All images are those of one test image (a capsule) under the EMA generator of best.pt of the given
L2 run. --frames also writes the last frame of every step as PNG to the given folder, for checking.

What the diagram shows, as in generator_losses and discriminator_losses ("loop" variant):
  pass 1  y = G(x, c)                       hue, chroma and change losses on y
  pass 2  x_back = G(clip(y) + noise, red)  cycle loss |x_back - x|; D's generated input
  pass 3  direct = G(x, b), no gradient     reference for pass 4
  pass 4  two = G(clip(y) + noise, b)       path loss |two - direct|; its own noise draw
D compares real red images (a separate batch) with x_back.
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
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Wedge
from PIL import Image

from condinv.conditions import measure_hue
from condinv.data import N_HUES, ShapesData, hue_vector, to_float
from condinv.models import Generator
from condinv.train import Config, noisy_channel

ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
FRAMES_DIR = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--frames=")), None)
RUN = Path(ARGS[0] if ARGS else "runs/sel_l2_s0")
OUT_GIF, OUT_PNG = Path("docs/assets/v1/overview.gif"), Path("docs/assets/v1/overview.png")
W, H, DPI = 16, 9, 110  # 1760 x 990 pixels

INK, INK2, BASE = "#191919", "#666666", "#8c8c8c"
C_X, C_Y, C_D, C_BACK, C_PATH = INK, "#257de0", "#f47230", "#00b894", "#f2a600"
G_FILL, D_FILL = "#e8f1fc", "#fdeee6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 19, "text.color": INK})

# ---- the example ----
dev = torch.device("cuda")
cfg = Config(**{k: v for k, v in json.load(open(RUN / "config.json")).items() if k in Config.__dataclass_fields__})
G = Generator().to(dev).eval()
G.load_state_dict(torch.load(RUN / "best.pt", map_location=dev, weights_only=False)["G_ema"])
table = torch.from_numpy(hue_vector(np.arange(N_HUES))).to(dev)
ds = ShapesData("test")
TID, TID_REAL = ds.tids[410], ds.tids[123]  # the example, and another real red image for D
BLUE, GREEN = 7, 4


def t(img_u8):
    return torch.from_numpy(to_float(img_u8)).permute(0, 3, 1, 2).to(dev)


def u8(x):
    return ((x.clamp(-1, 1).permute(0, 2, 3, 1) + 1) * 127.5).round().byte().cpu().numpy()[0]


gen = torch.Generator(device=dev).manual_seed(0)
x = t(ds.source([TID]))
core = torch.from_numpy(ds.mask_core([TID])).to(dev)
with torch.no_grad():
    y = G(x, table[[BLUE]])
    x_back = G(noisy_channel(y, cfg.loop_noise, gen), table[[0]])
    direct = G(x, table[[GREEN]])
    two = G(noisy_channel(y, cfg.loop_noise, gen), table[[GREEN]])  # own noise draw, as in training
    hue_y = float(np.arctan2(*measure_hue(y.clamp(-1, 1), core)[0].cpu().numpy()[::-1]) / (2 * np.pi) % 1)
X, Y, XB, TWO, DIRECT = u8(x), u8(y), u8(x_back), u8(two), u8(direct)
XR = ds.source([TID_REAL])[0]
CHANGE = ((y.clamp(-1, 1) - x).abs().mean(1) * 127.5)[0].cpu().numpy()


def hue_rgb(h):
    return colorsys.hsv_to_rgb(h, 1, 1)


def ease(p):
    p = min(max(p, 0.0), 1.0)
    return p * p * (3 - 2 * p)


# ---- layout (figure fractions) ----
IW = 0.1
IH = IW * W / H
GW, GH = 0.072, 0.075
P_X, P_G1, P_Y = (0.075, 0.5), (0.195, 0.5), (0.33, 0.5)
P_G2, P_BACK, P_D, P_REAL = (0.47, 0.18), (0.6, 0.18), (0.76, 0.18), (0.92, 0.18)
P_G3, TOP = (0.45, 0.93), 0.93
P_G4 = (0.6, 0.5)
P_RG, P_RBG = (0.755, 0.765), (0.9, 0.765)
P_METER, P_CHANGE = (0.285, 0.8), (0.385, 0.8)


def top(p, h=IH):
    return p[1] + h / 2


def bottom(p, h=IH):
    return p[1] - h / 2


def left(p, w=IW):
    return p[0] - w / 2


def right(p, w=IW):
    return p[0] + w / 2


# arrows of each pass, as polylines; the last point gets the arrow head
PASSES = {
    1: [[(right(P_X), 0.5), (left(P_G1, GW), 0.5)],
        [(right(P_G1, GW), 0.5), (left(P_Y), 0.5)],
        [(P_Y[0] - 0.03, top(P_Y)), (P_METER[0], 0.735)],
        [(P_Y[0] + 0.03, top(P_Y)), (P_CHANGE[0], 0.735)]],
    2: [[(P_Y[0] + 0.035, bottom(P_Y)), (P_Y[0] + 0.035, P_G2[1]), (left(P_G2, GW), P_G2[1])],
        [(right(P_G2, GW), P_G2[1]), (left(P_BACK), P_G2[1])],
        [(right(P_BACK), P_D[1]), (P_D[0] - 0.032, P_D[1])],
        [(left(P_REAL), P_D[1]), (P_D[0] + 0.032, P_D[1])]],
    3: [[(P_X[0], top(P_X)), (P_X[0], TOP), (left(P_G3, GW), TOP)],
        [(right(P_G3, GW), TOP), (0.665, TOP), (0.665, P_RG[1]), (left(P_RG), P_RG[1])]],
    4: [[(right(P_Y), 0.5), (left(P_G4, GW), 0.5)],
        [(right(P_G4, GW), 0.5), (P_RBG[0], 0.5), (P_RBG[0], bottom(P_RBG))]],
}
DASHED = {3}


class Frame:
    def __init__(self):
        self.fig = plt.figure(figsize=(W, H), dpi=DPI, facecolor="white")

    def image(self, p, img, label, color, scale=1.0, cmap=None, vmax=160, above=False, fs=19):
        w, h = IW * scale, IH * scale
        ax = self.fig.add_axes([p[0] - w / 2, p[1] - h / 2, w, h])
        ax.imshow(img, interpolation="nearest", cmap=cmap, vmin=0, vmax=vmax)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_edgecolor(color)
            s.set_linewidth(4.5 if scale >= 1 else 2.5)
        if label:
            y0, va = (p[1] + h / 2 + 0.012, "bottom") if above else (p[1] - h / 2 - 0.012, "top")
            self.fig.text(p[0], y0, label, ha="center", va=va, fontsize=fs)

    def box(self, p, text, ec, fc, w=GW, h=GH, dashed=False, chip=None, fs=21):
        self.fig.patches.append(FancyBboxPatch((p[0] - w / 2, p[1] - h / 2), w, h, transform=self.fig.transFigure,
                                               boxstyle="round,pad=0,rounding_size=0.01", fc=fc, ec=ec, lw=2.4,
                                               ls=(0, (4, 3)) if dashed else "-"))
        self.fig.text(p[0] - (0.014 if chip is not None else 0), p[1], text, ha="center", va="center", fontsize=fs,
                      color=INK2 if dashed else INK)
        if chip is not None:
            self.fig.patches.append(FancyBboxPatch((p[0] + w / 2 - 0.032, p[1] - 0.017), 0.022, 0.034,
                                                   transform=self.fig.transFigure, ec="none", fc=hue_rgb(chip / 10),
                                                   boxstyle="round,pad=0,rounding_size=0.004"))

    def path(self, pts, color, lw, g=1.0, dashed=False, alpha=1.0):
        """Polyline grown to fraction g of its length, arrow head at the end."""
        if g <= 0.01 or alpha <= 0.01:
            return
        seg = [np.hypot(q[0] - p[0], q[1] - p[1]) for p, q in zip(pts, pts[1:])]
        todo = g * sum(seg)
        for i, ((p, q), L) in enumerate(zip(zip(pts, pts[1:]), seg)):
            if todo <= 0:
                break
            f = min(todo / L, 1)
            tip = f < 1 or i == len(seg) - 1
            q2 = (p[0] + (q[0] - p[0]) * f, p[1] + (q[1] - p[1]) * f)
            self.fig.patches.append(FancyArrowPatch(p, q2, transform=self.fig.transFigure,
                                                    arrowstyle="-|>" if tip else "-", mutation_scale=24, lw=lw,
                                                    color=color, alpha=alpha, ls=(0, (5, 2.5)) if dashed else "-",
                                                    shrinkA=0, shrinkB=0, capstyle="butt", joinstyle="miter"))
            todo -= L

    def meter(self, p):
        r = 0.034
        ax = self.fig.add_axes([p[0] - r, p[1] - r * W / H, 2 * r, 2 * r * W / H])
        ax.set_xlim(-1.15, 1.15)
        ax.set_ylim(-1.15, 1.15)
        ax.set_aspect("equal")
        ax.axis("off")
        for k in range(72):
            ax.add_patch(Wedge((0, 0), 1, k * 5, k * 5 + 5.5, width=0.3, fc=hue_rgb(k / 72), ec="none"))
        ang = 2 * np.pi * hue_y
        ax.annotate("", (0.78 * np.cos(ang), 0.78 * np.sin(ang)), (0, 0),
                    arrowprops=dict(arrowstyle="-|>", color=INK, lw=2.5, mutation_scale=16))
        ax.add_patch(plt.Circle((0, 0), 0.09, color=INK))

    def text(self, x, y, s, **kw):
        self.fig.text(x, y, s, **kw)

    def done(self):
        buf = io.BytesIO()
        self.fig.savefig(buf, format="png", dpi=DPI, facecolor="white")
        plt.close(self.fig)
        buf.seek(0)
        return Image.open(buf).convert("RGB")


def draw(active=None, g=1.0, compare=0.0, static=False):
    """active: pass whose arrows are darkened (grown to fraction g); compare: strength of the final
    highlight of the two green outputs; static: all arrows dark, for the PNG."""
    f = Frame()
    lab = dict(fontsize=17, color=INK2, ha="center")
    # arrows: light base for all passes, dark overlay for the active one
    for k, paths in PASSES.items():
        for pts in paths:
            f.path(pts, INK2 if static else BASE, 2.5, dashed=k in DASHED)
    if active is not None:
        for pts in PASSES[active]:
            f.path(pts, INK, 3.8, g=g, dashed=active in DASHED)
    # pass labels, darker while their pass is active
    for k, (px, py, ha) in {1: (P_G1[0], 0.56, "center"), 2: (P_Y[0] + 0.023, 0.3, "right"),
                            3: (0.25, TOP + 0.012, "center"), 4: (P_G4[0], 0.56, "center")}.items():
        on = static or k == active
        f.text(px, py, f"pass {k}", fontsize=17, ha=ha, va="bottom" if ha == "center" else "center",
               color=INK if on else INK2, weight="bold" if on else "normal")
    f.text(P_Y[0] + 0.047, 0.3, "+ noise", fontsize=17, color=INK2, va="center")
    f.text((right(P_Y) + left(P_G4, GW)) / 2, 0.515, "+ noise", va="bottom", **lab)
    # nodes
    f.image(P_X, X, "x (real)", C_X)
    f.box(P_G1, "G", C_Y, G_FILL, chip=BLUE)
    f.image(P_Y, Y, "y", C_Y)
    f.meter(P_METER)
    f.text(P_METER[0] - 0.045, P_METER[1], "hue check:\nobject is blue", va="center", fontsize=17, color=INK2,
           ha="right", linespacing=1.3)
    f.image(P_CHANGE, CHANGE, None, BASE, scale=0.55, cmap="Greys")
    f.text(P_CHANGE[0] + 0.037, P_CHANGE[1], "change check:\n|y − x|, object only", va="center", fontsize=17,
           color=INK2, ha="left", linespacing=1.3)
    f.box(P_G2, "G", C_Y, G_FILL, chip=0)
    f.image(P_BACK, XB, "reconstructed\nred image", C_BACK)
    f.text(P_BACK[0], top(P_BACK) + 0.012, "x_back, cycle loss vs x", va="bottom", style="italic", **lab)
    f.box(P_D, "D", C_D, D_FILL, w=0.06, h=0.075)
    f.text(P_D[0], bottom(P_D, 0.075) - 0.012, "real or\ngenerated?", va="top", **lab)
    f.image(P_REAL, XR, "real red\ntraining sample", C_X)
    f.box(P_G3, "G", BASE, "white", dashed=True, chip=GREEN)
    f.text(P_G3[0], P_G3[1] - GH / 2 - 0.01, "stop gradient", va="top", **lab)
    f.box(P_G4, "G", C_Y, G_FILL, chip=GREEN)
    f.image(P_RG, DIRECT, "Red → Green", C_PATH, above=True)
    f.image(P_RBG, TWO, "Red → Blue → Green", C_PATH, above=True)
    f.text((P_RG[0] + P_RBG[0]) / 2, P_RG[1], "≈", fontsize=36, ha="center", va="center")
    cmp_on = static or compare > 0.5
    f.text((P_RG[0] + P_RBG[0]) / 2, bottom(P_RG) - 0.015, "path loss", fontsize=17, ha="center", va="top",
           style="italic", color=INK if cmp_on else INK2, weight="bold" if cmp_on else "normal")
    if compare > 0.01:
        x0, x1 = left(P_RG) - 0.03, 0.982
        y0, y1 = bottom(P_RG) - 0.06, top(P_RG) + 0.07
        f.fig.patches.append(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, transform=f.fig.transFigure,
                                            boxstyle="round,pad=0,rounding_size=0.012", fc="none", ec=C_PATH,
                                            lw=3.5, alpha=compare))
    return f.done()


def main():
    steps = 8  # frames while a highlight grows or fades
    frames, durations, stills = [], [], []

    def hold(img, ms):
        frames.append(img)
        durations.append(ms)
        stills.append(img)

    hold(draw(), 1500)
    for k in (1, 2, 3, 4):
        for j in range(1, steps):
            frames.append(draw(k, ease(j / steps)))
            durations.append(70)
        hold(draw(k, 1.0), 2600)
    for j in range(1, steps):
        frames.append(draw(compare=ease(j / steps)))
        durations.append(70)
    hold(draw(compare=1.0), 5000)

    small = [f.resize((f.width // 4, f.height // 4), Image.Resampling.NEAREST) for f in stills]
    mosaic = Image.new("RGB", (small[0].width, small[0].height * len(small)))
    for i, f in enumerate(small):
        mosaic.paste(f, (0, i * f.height))
    pal = mosaic.quantize(colors=256, method=Image.Quantize.MEDIANCUT)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    q[0].save(OUT_GIF, save_all=True, append_images=q[1:], duration=durations, loop=0, optimize=True)
    still = draw(static=True)
    still.save(OUT_PNG, optimize=True)
    print(OUT_GIF, f"{len(frames)} frames, {frames[0].size[0]} x {frames[0].size[1]} px, "
                   f"{OUT_GIF.stat().st_size / 1e6:.1f} MB, {sum(durations) / 1000:.0f} s")
    print(OUT_PNG, f"{OUT_PNG.stat().st_size / 1e6:.2f} MB")
    if FRAMES_DIR:
        Path(FRAMES_DIR).mkdir(parents=True, exist_ok=True)
        for i, f in enumerate(stills):
            f.save(Path(FRAMES_DIR) / f"step_{i}.png")


if __name__ == "__main__":
    main()
