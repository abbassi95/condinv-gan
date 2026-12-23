"""Inference demo for the top of the README: docs/assets/v1/demo.gif.

Usage: python scripts/figures_v1/make_demo_gif.py [runs/sel_l2_s0] [--frames=<folder>]

Fixed layout: red input image -> trained generator -> recoloured output, with the target hue as a
swatch above the generator. Each example shows another red test image and another target hue, in
this order: the two inputs appear, their arrows into the generator light up, the generator glows
briefly, and the output is revealed from left to right. The glow is a short pause for the eye; the
model itself takes milliseconds. Every output is a forward pass of the EMA generator of best.pt with
the same call as in training, G(x, hue_vector(h)), and the reveal only shows output pixels (no
blending with the input).

The inputs are not hand-picked: test tuples drawn with a fixed seed, the four shapes in turn, and the
object scale in the upper half so the object is large enough to see.
--frames writes the finished frame of every example as PNG to the given folder, for checking.
"""

import colorsys
import sys
from pathlib import Path

import numpy as np
import torch
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from condinv.data import N_HUES, ShapesData, factor_indices, hue_vector, image_index, to_float
from condinv.models import Generator

ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
FRAMES_DIR = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--frames=")), None)
RUN = Path(ARGS[0] if ARGS else "runs/sel_l2_s0")
OUT = Path("docs/assets/v1/demo.gif")
HUES = [7, 1, 4, 9, 2, 5]  # blue first, then six different hues
HUE_NAMES = ["red", "orange", "yellow", "lime", "green", "cyan", "azure", "blue", "violet", "magenta"]
SEED = 0

S = 2  # supersampling for the vector parts
WIDTH, HEIGHT = 1600, 800
IMG = 500
X_IN, X_OUT, Y_IMG = 90, 1010, 215
GX, GY, GW, GH = 800, Y_IMG + IMG / 2, 230, 120  # generator box (centre, size)
SW, SW_Y = 78, 270  # swatch size and centre
BG, INK, INK2, BASE = (247, 247, 245), (25, 25, 25), (105, 105, 105), (150, 150, 150)
G_FILL, G_EDGE, G_GLOW = (232, 241, 252), (37, 125, 224), (196, 222, 252)
PLACEHOLDER = (205, 205, 200)

dev = torch.device("cuda")
G = Generator().to(dev).eval()
G.load_state_dict(torch.load(RUN / "best.pt", map_location=dev, weights_only=False)["G_ema"])
ds = ShapesData("test")
fac = factor_indices(image_index(ds.tids, 0)).T  # (6, tuples); 3 is the scale (0..7), 4 the shape (0..3)
rng = np.random.default_rng(SEED)
TIDS = [int(rng.choice(ds.tids[(fac[4] == k % 4) & (fac[3] >= 4)])) for k in range(len(HUES))]
SRCS = ds.source(np.array(TIDS))


@torch.no_grad()
def generate(src: np.ndarray, h: int) -> np.ndarray:
    """Model output for one uint8 RGB input and hue index h, as uint8 RGB."""
    x = torch.from_numpy(to_float(src[None])).permute(0, 3, 1, 2).to(dev)
    y = G(x, torch.from_numpy(hue_vector([h])).to(dev)).clamp(-1, 1)
    return ((y[0].permute(1, 2, 0) + 1) * 127.5).round().byte().cpu().numpy()


OUTPUTS = [generate(src, h) for src, h in zip(SRCS, HUES)]


def font(size, bold=False):
    path = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans",
                                                             weight="bold" if bold else "normal"))
    return ImageFont.truetype(path, size * S)


F_HEAD, F_LABEL, F_BOX = font(34, bold=True), font(26), font(27)


def hue_rgb(h):
    return tuple(round(255 * v) for v in colorsys.hsv_to_rgb((h % N_HUES) / N_HUES, 1, 1))


def mix(a, b, t):
    return tuple(round(u + (v - u) * t) for u, v in zip(a, b))


def ease(p):
    p = min(max(p, 0.0), 1.0)
    return p * p * (3 - 2 * p)


def arrow(d, x0, y0, x1, y1, glow):
    """Straight arrow, horizontal or vertical, head at (x1, y1); glow in [0, 1] darkens and thickens it."""
    color, width, L = mix(BASE, INK, glow), 3 + 3 * glow, 20
    if y0 == y1:
        d.line([x0 * S, y0 * S, (x1 - L) * S, y1 * S], fill=color, width=round(width * S))
        d.polygon([((x1 - L) * S, (y1 - 11) * S), (x1 * S, y1 * S), ((x1 - L) * S, (y1 + 11) * S)], fill=color)
    else:
        d.line([x0 * S, y0 * S, x1 * S, (y1 - L) * S], fill=color, width=round(width * S))
        d.polygon([((x1 - 11) * S, (y1 - L) * S), (x1 * S, y1 * S), ((x1 + 11) * S, (y1 - L) * S)], fill=color)


def frame(k, a_in=0.0, a_hue=0.0, g_glow=0.0, a_out=0.0, reveal=1.0):
    """Example k. a_in, a_hue, a_out: highlight of the input, target and output arrows; g_glow: glow of
    the generator; reveal: fraction of the output shown from the left (0 = placeholder only)."""
    im = Image.new("RGB", (WIDTH * S, HEIGHT * S), BG)
    d = ImageDraw.Draw(im)
    d.text((WIDTH / 2 * S, 70 * S), "Trained on red objects only. Recolors to a requested hue.", font=F_HEAD,
           fill=INK, anchor="mm")
    # input, nearest-neighbour so the 64 px are shown as they are
    im.paste(Image.fromarray(SRCS[k]).resize((IMG * S, IMG * S), Image.Resampling.NEAREST), (X_IN * S, Y_IMG * S))
    # output: dashed placeholder, then the real output revealed from the left
    x0, y0, x1, y1 = X_OUT * S, Y_IMG * S, (X_OUT + IMG) * S, (Y_IMG + IMG) * S
    for t in range(0, IMG, 24):  # dashed outline
        e = min(t + 12, IMG)
        for seg in ([x0 + t * S, y0, x0 + e * S, y0], [x0 + t * S, y1 - S, x0 + e * S, y1 - S],
                    [x0, y0 + t * S, x0, y0 + e * S], [x1 - S, y0 + t * S, x1 - S, y0 + e * S]):
            d.line(seg, fill=PLACEHOLDER, width=2 * S)
    w = round(IMG * reveal)
    if w > 0:
        out = Image.fromarray(OUTPUTS[k]).resize((IMG * S, IMG * S), Image.Resampling.NEAREST)
        im.paste(out.crop((0, 0, w * S, IMG * S)), (x0, y0))
        if w < IMG:
            d.line([x0 + w * S, y0, x0 + w * S, y1], fill=INK, width=2 * S)
    ylab = Y_IMG + IMG + 22
    d.text(((X_IN + IMG / 2) * S, ylab * S), "Red input", font=F_LABEL, fill=INK2, anchor="ma")
    d.text(((X_OUT + IMG / 2) * S, ylab * S), "Recolored output", font=F_LABEL, fill=INK2, anchor="ma")
    # generator
    d.rounded_rectangle([(GX - GW / 2) * S, (GY - GH / 2) * S, (GX + GW / 2) * S, (GY + GH / 2) * S],
                        radius=16 * S, fill=mix(G_FILL, G_GLOW, g_glow), outline=G_EDGE,
                        width=round((3 + 2 * g_glow) * S))
    d.multiline_text((GX * S, GY * S), "Trained\ngenerator", font=F_BOX, fill=INK, anchor="mm", align="center",
                     spacing=6 * S)
    arrow(d, X_IN + IMG + 22, GY, GX - GW / 2 - 12, GY, a_in)
    arrow(d, GX + GW / 2 + 12, GY, X_OUT - 22, GY, a_out)
    # target hue: swatch with its name, and its arrow into the generator
    h = HUES[k]
    d.rounded_rectangle([(GX - SW / 2) * S, (SW_Y - SW / 2) * S, (GX + SW / 2) * S, (SW_Y + SW / 2) * S],
                        radius=12 * S, fill=hue_rgb(h))
    d.text(((GX + SW / 2 + 16) * S, SW_Y * S), HUE_NAMES[h], font=F_LABEL, fill=INK2, anchor="lm")
    arrow(d, GX, SW_Y + SW / 2 + 12, GX, GY - GH / 2 - 10, a_hue)
    d.text(((GX + 22) * S, ((SW_Y + SW / 2 + GY - GH / 2) / 2) * S), "Target hue", font=F_LABEL,
           fill=mix(INK2, INK, a_hue), anchor="lm")
    return im.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)


def sequence(k):
    """Frames and durations (ms) for example k: inputs, arrows in, generator, output, hold."""
    seq = [(frame(k, reveal=0), 300)]
    for j in (1, 2):
        seq.append((frame(k, a_in=j / 2, reveal=0), 60))
    for j in (1, 2):
        seq.append((frame(k, a_in=1, a_hue=j / 2, reveal=0), 60))
    for j in range(1, 5):  # generator glows up and down
        seq.append((frame(k, a_in=1, a_hue=1, g_glow=np.sin(np.pi * j / 5), reveal=0), 80))
    for j in range(1, 6):
        seq.append((frame(k, a_in=1, a_hue=1, a_out=1, reveal=ease(j / 5)), 50))
    seq.append((frame(k, a_out=1), 1000))
    return seq


def fit_palette(pixels: np.ndarray, n: int, iters: int = 12) -> np.ndarray:
    """k-means colours for an (N, 3) array, started from Pillow's median cut."""
    start = Image.fromarray(pixels[None]).quantize(colors=n, method=Image.Quantize.MEDIANCUT)
    centres = np.asarray(start.getpalette()[: 3 * n], np.float32).reshape(-1, 3)
    px = pixels.astype(np.float32)
    for _ in range(iters):
        lab = np.concatenate([((px[a:a + 50000, None] - centres[None]) ** 2).sum(-1).argmin(1)
                              for a in range(0, len(px), 50000)])
        for c in range(len(centres)):
            m = lab == c
            if m.any():
                centres[c] = px[m].mean(0)
    return centres.round().clip(0, 255).astype(np.uint8)


def quantize(frames):
    """One palette for all frames, so Pillow stores only the region that changed in each frame. It holds
    the exact interface colours, ramps for anti-aliased edges, and k-means colours fitted to every pixel
    of the inputs and of the model outputs."""
    fixed = [BG, INK, INK2, BASE, G_FILL, G_EDGE, G_GLOW, PLACEHOLDER] + [hue_rgb(h) for h in HUES]
    fixed += [mix(BG, INK, t) for t in np.linspace(0.08, 0.92, 14)] + [mix(G_FILL, G_GLOW, t) for t in (0.33, 0.66)]
    fixed += [mix(BG, G_EDGE, t) for t in (0.33, 0.66)] + [mix(BG, hue_rgb(h), 0.5) for h in HUES]
    pixels = np.concatenate([s.reshape(-1, 3) for s in SRCS] + [o.reshape(-1, 3) for o in OUTPUTS])
    learned = fit_palette(pixels, 256 - len(fixed))
    pal = Image.new("P", (1, 1))
    pal.putpalette(np.concatenate([np.array(fixed, np.uint8), learned]).reshape(-1).tolist())
    return [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]


def main():
    frames, durations, stills = [], [], []
    for k in range(len(HUES)):
        for f, ms in sequence(k):
            frames.append(f)
            durations.append(ms)
        stills.append(frames[-1])
    q = quantize(frames)
    q[0].save(OUT, save_all=True, append_images=q[1:], duration=durations, loop=0, optimize=True, disposal=1)
    print(OUT, f"{len(frames)} frames, {WIDTH} x {HEIGHT} px, {OUT.stat().st_size / 1e6:.1f} MB, "
               f"{sum(durations) / 1000:.1f} s, test tuples {TIDS}")
    if FRAMES_DIR:
        Path(FRAMES_DIR).mkdir(parents=True, exist_ok=True)
        for k, f in enumerate(stills):
            f.save(Path(FRAMES_DIR) / f"example_{k}_{HUE_NAMES[HUES[k]]}.png")
        frame(0, a_in=1, a_hue=1, g_glow=0.95, reveal=0).save(Path(FRAMES_DIR) / "thinking.png")
        frame(0, a_in=1, a_hue=1, a_out=1, reveal=0.5).save(Path(FRAMES_DIR) / "reveal.png")


if __name__ == "__main__":
    main()
