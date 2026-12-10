"""Inference demo for the top of the README: docs/assets/demo.gif.

Usage: python scripts/make_demo_gif.py [runs/sel_l2_s0] [--frames=<folder>]

Fixed layout: red input image -> trained generator -> recoloured output, with the target hue as a
swatch above the generator. The target goes through the nine hues of 3D Shapes other than red,
starting at blue. When it changes, the arrow from the swatch into the generator is highlighted for a
moment and the output switches. Every output is a forward pass of the EMA generator of best.pt with
the same call as in training, G(x, hue_vector(h)), for the hue h that the swatch shows.
--frames writes one PNG per hue to the given folder, for checking.
"""

import colorsys
import sys
from pathlib import Path

import numpy as np
import torch
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from condinv.data import N_HUES, ShapesData, hue_vector, to_float
from condinv.models import Generator

ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
FRAMES_DIR = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--frames=")), None)
RUN = Path(ARGS[0] if ARGS else "runs/sel_l2_s0")
OUT = Path("docs/assets/demo.gif")
TID_INDEX = 410  # test capsule used in the other figures; its object error is close to the test mean
HUES = [7, 8, 9, 1, 2, 3, 4, 5, 6]  # start at blue

S = 2  # supersampling for the vector parts
WIDTH, HEIGHT = 1600, 800
IMG = 500
X_IN, X_OUT, Y_IMG = 90, 1010, 215
GX, GY, GW, GH = 800, Y_IMG + IMG / 2, 230, 120  # generator box (centre, size)
SW, SW_Y = 78, 270  # swatch size and centre
BG, INK, INK2, BASE = (247, 247, 245), (25, 25, 25), (105, 105, 105), (150, 150, 150)
G_FILL, G_EDGE = (232, 241, 252), (37, 125, 224)
HOLD_MS, PULSE_MS, PULSE = 640, 55, 4  # per hue: PULSE highlight frames, then a hold

dev = torch.device("cuda")
G = Generator().to(dev).eval()
G.load_state_dict(torch.load(RUN / "best.pt", map_location=dev, weights_only=False)["G_ema"])
ds = ShapesData("test")
tid = ds.tids[TID_INDEX]
SRC = ds.source([tid])[0]
x = torch.from_numpy(to_float(SRC[None])).permute(0, 3, 1, 2).to(dev)


@torch.no_grad()
def generate(h: int) -> np.ndarray:
    """Model output for hue index h, as uint8 RGB."""
    y = G(x, torch.from_numpy(hue_vector([h])).to(dev)).clamp(-1, 1)
    return ((y[0].permute(1, 2, 0) + 1) * 127.5).round().byte().cpu().numpy()


OUTPUTS = {h: generate(h) for h in HUES}


def font(size, bold=False):
    path = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans",
                                                             weight="bold" if bold else "normal"))
    return ImageFont.truetype(path, size * S)


F_HEAD, F_LABEL, F_BOX = font(34, bold=True), font(26), font(27)


def hue_rgb(h):
    return tuple(round(255 * v) for v in colorsys.hsv_to_rgb((h % N_HUES) / N_HUES, 1, 1))


def mix(a, b, t):
    return tuple(round(u + (v - u) * t) for u, v in zip(a, b))


def arrow(d, x0, y0, x1, y1, color, width):
    """Straight arrow, horizontal or vertical, head at (x1, y1)."""
    L = 20
    if y0 == y1:
        sx = 1 if x1 > x0 else -1
        d.line([x0 * S, y0 * S, (x1 - sx * L) * S, y1 * S], fill=color, width=round(width * S))
        d.polygon([((x1 - sx * L) * S, (y1 - 11) * S), (x1 * S, y1 * S), ((x1 - sx * L) * S, (y1 + 11) * S)],
                  fill=color)
    else:
        d.line([x0 * S, y0 * S, x1 * S, (y1 - L) * S], fill=color, width=round(width * S))
        d.polygon([((x1 - 11) * S, (y1 - L) * S), (x1 * S, y1 * S), ((x1 + 11) * S, (y1 - L) * S)], fill=color)


def frame(h: int, glow: float) -> Image.Image:
    """h: target hue index; glow in [0, 1]: highlight of the target arrow."""
    im = Image.new("RGB", (WIDTH * S, HEIGHT * S), BG)
    d = ImageDraw.Draw(im)
    d.text((WIDTH / 2 * S, 70 * S), "Trained on red objects only. Recolors to a requested hue.", font=F_HEAD,
           fill=INK, anchor="mm")
    # images, nearest-neighbour so the 64 px are shown as they are
    for x0, img in ((X_IN, SRC), (X_OUT, OUTPUTS[h])):
        im.paste(Image.fromarray(img).resize((IMG * S, IMG * S), Image.Resampling.NEAREST), (x0 * S, Y_IMG * S))
    ylab = Y_IMG + IMG + 22
    d.text(((X_IN + IMG / 2) * S, ylab * S), "Red input", font=F_LABEL, fill=INK2, anchor="ma")
    d.text(((X_OUT + IMG / 2) * S, ylab * S), "Recolored output", font=F_LABEL, fill=INK2, anchor="ma")
    # generator
    d.rounded_rectangle([(GX - GW / 2) * S, (GY - GH / 2) * S, (GX + GW / 2) * S, (GY + GH / 2) * S],
                        radius=16 * S, fill=G_FILL, outline=G_EDGE, width=3 * S)
    d.multiline_text((GX * S, GY * S), "Trained\ngenerator", font=F_BOX, fill=INK, anchor="mm", align="center",
                     spacing=6 * S)
    arrow(d, X_IN + IMG + 22, GY, GX - GW / 2 - 12, GY, BASE, 3)
    arrow(d, GX + GW / 2 + 12, GY, X_OUT - 22, GY, BASE, 3)
    # target hue: swatch, and its arrow into the generator
    d.rounded_rectangle([(GX - SW / 2) * S, (SW_Y - SW / 2) * S, (GX + SW / 2) * S, (SW_Y + SW / 2) * S],
                        radius=12 * S, fill=hue_rgb(h))
    arrow(d, GX, SW_Y + SW / 2 + 12, GX, GY - GH / 2 - 10, mix(BASE, INK, glow), 3 + 3 * glow)
    d.text(((GX + 22) * S, ((SW_Y + SW / 2 + GY - GH / 2) / 2) * S), "Target hue", font=F_LABEL,
           fill=mix(INK2, INK, glow), anchor="lm")
    return im.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)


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
    of the input and of the model outputs."""
    fixed = [BG, INK, INK2, BASE, G_FILL, G_EDGE] + [hue_rgb(h) for h in HUES]
    fixed += [mix(BG, INK, t) for t in np.linspace(0.08, 0.92, 14)]
    fixed += [mix(BG, G_EDGE, t) for t in (0.33, 0.66)] + [mix(BG, hue_rgb(h), 0.5) for h in HUES]
    pixels = np.concatenate([SRC.reshape(-1, 3)] + [o.reshape(-1, 3) for o in OUTPUTS.values()])
    learned = fit_palette(pixels, 256 - len(fixed))
    pal = Image.new("P", (1, 1))
    pal.putpalette(np.concatenate([np.array(fixed, np.uint8), learned]).reshape(-1).tolist())
    return [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]


def main():
    frames, durations, stills = [], [], []
    for h in HUES:
        for j in range(PULSE):
            frames.append(frame(h, 1 - j / PULSE))
            durations.append(PULSE_MS)
        frames.append(frame(h, 0.0))
        durations.append(HOLD_MS)
        stills.append(frames[-PULSE - 1])  # with the arrow highlighted
    q = quantize(frames)
    q[0].save(OUT, save_all=True, append_images=q[1:], duration=durations, loop=0, optimize=True, disposal=1)
    print(OUT, f"{len(frames)} frames, {WIDTH} x {HEIGHT} px, {OUT.stat().st_size / 1e6:.1f} MB, "
               f"{sum(durations) / 1000:.1f} s")
    if FRAMES_DIR:
        Path(FRAMES_DIR).mkdir(parents=True, exist_ok=True)
        for h, f in zip(HUES, stills):
            f.save(Path(FRAMES_DIR) / f"hue_{h}.png")


if __name__ == "__main__":
    main()
