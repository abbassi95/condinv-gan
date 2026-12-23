"""Shared style and drawing code of all figures and animations.

A Canvas collects SVG elements. Text and formulas are typeset with Typst and stored as outlines, so a
figure looks the same in every browser and needs no fonts. Static figures are written as SVG, PDF and
PNG; animations render one Canvas per frame and are encoded as GIF and MP4 with FFmpeg.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import os
import re
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import font_source_sans_pro
import imageio_ffmpeg
import numpy as np
import resvg_py
import typst
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "docs" / "assets"
FONTS = [str(Path(font_source_sans_pro.__file__).parent / "files")]
CACHE = Path(tempfile.gettempdir()) / "condinv_text_cache"

# ---- style ----
BG, PANEL = "#ffffff", "#f5f6f8"
INK, INK2, INK3 = "#1a1d21", "#59616b", "#98a0aa"  # text, secondary text, inactive
RULE, HAIR = "#c6ccd3", "#e4e7eb"  # outlines, gridlines
PROPOSED, BASELINE, REFERENCE = "#0b66b0", "#d9620b", "#6b7280"  # methods
GEN, GEN_FILL = "#0b66b0", "#e8f1f9"  # generator
DISC, DISC_FILL = "#7b4ea3", "#f2ecf7"  # discriminator
GRAD = "#c2255c"  # gradients
LOSS, LOSS_FILL = "#8a6100", "#fcf5e3"  # loss terms
SMALL, BODY, LEAD, TITLE = 22, 26, 30, 38  # type sizes for a canvas of about 1400 units

HUE_NAMES = ["red", "orange", "yellow", "lime", "green", "cyan", "azure", "blue", "violet", "magenta"]


def hue_color(h: int) -> str:
    """Fully saturated colour of one of the ten hues of the data set."""
    import colorsys
    return "#%02x%02x%02x" % tuple(round(255 * v) for v in colorsys.hsv_to_rgb(h / 10, 1, 1))


def mix(a: str, b: str, f: float) -> str:
    """Colour between a (f=0) and b (f=1)."""
    p, q = (np.array([int(c[i:i + 2], 16) for i in (1, 3, 5)]) for c in (a, b))
    return "#%02x%02x%02x" % tuple(int(round(v)) for v in p + (q - p) * f)


# ---- data ----
@lru_cache
def load():
    """(images, numbers) written by collect.py."""
    with np.load(ROOT / "outputs" / "figure_data.npz") as z:
        images = {k: z[k] for k in z.files}
    return images, json.loads((ROOT / "outputs" / "figure_data.json").read_text())


ERR_MAX = 60  # grey levels at which every error map saturates


def error_map(a, b) -> np.ndarray:
    """|a - b| in grey levels (mean over RGB) as an image, white (0) to black (ERR_MAX and more)."""
    e = np.abs(a.astype(np.float32) - b.astype(np.float32)).mean(-1) / ERR_MAX
    e = e.clip(0, 1)[..., None]
    return ((1 - e) * np.array([255, 255, 255]) + e * np.array([26, 29, 33])).round().astype(np.uint8)


# ---- text ----
@lru_cache(maxsize=None)
def _typeset(markup: str, weight: int, italic: bool):
    """(width, svg body, {glyph id: symbol}) at 20 pt; the baseline is at y = 26."""
    src = f"""#set page(width: auto, height: auto, margin: 0pt, fill: none)
#set text(font: "Source Sans Pro", size: 20pt, weight: {weight}, style: "{'italic' if italic else 'normal'}")
#box(height: 2em, width: 0pt, baseline: 0.7em);{markup}"""
    f = CACHE / (hashlib.sha1(src.encode()).hexdigest() + ".svg")
    if f.exists():
        svg = f.read_text("utf-8")
    else:
        svg = typst.compile(src.encode(), format="svg", font_paths=FONTS, ignore_system_fonts=True).decode()
        CACHE.mkdir(exist_ok=True)
        tmp = f.with_suffix(f".{os.getpid()}")
        tmp.write_text(svg, "utf-8")
        tmp.replace(f)
    w, h = map(float, re.search(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', svg).groups())
    if h > 40.01:
        raise ValueError(f"text too tall for one line: {markup}")
    symbols = dict(re.findall(r'(?s)<symbol id="([^"]+)"[^>]*>(.*?)</symbol>', svg))
    body = re.search(r"(?s)<svg[^>]*>(.*?)(?:<defs|</svg>)", svg).group(1).replace("xlink:href", "href")
    return w, body, symbols


def text_width(markup, size=BODY, weight=400, italic=False):
    return _typeset(markup, weight, italic)[0] * size / 20


class Canvas:
    def __init__(self, w: int, h: int, bg: str = BG, px: float = 1):
        self.w, self.h, self.px = w, h, px  # px: raster pixels per unit
        self.parts, self.symbols = [], {}
        self.rect(0, 0, w, h, fill=bg)

    def add(self, s):
        self.parts.append(s)

    @contextmanager
    def group(self, opacity=1.0, transform="", clip=None):
        """clip is a rectangle (x, y, w, h)."""
        a = f' opacity="{opacity:.3f}"' if opacity < 0.999 else ""
        a += f' transform="{transform}"' if transform else ""
        if clip:
            k = "c" + hashlib.sha1(repr(clip).encode()).hexdigest()[:10]
            x, y, w, h = clip
            self.add(f'<clipPath id="{k}"><rect x="{x:.2f}" y="{y:.2f}" width="{max(w, 0):.2f}" height="{h:.2f}"/></clipPath>')
            a += f' clip-path="url(#{k})"'
        self.add(f"<g{a}>")
        yield
        self.add("</g>")

    def rect(self, x, y, w, h, r=0, fill="none", stroke=None, sw=2, dash=None):
        s = f' stroke="{stroke}" stroke-width="{sw}"' if stroke else ""
        s += f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" rx="{r}" fill="{fill}"{s}/>')

    def circle(self, x, y, r, fill="none", stroke=None, sw=2):
        s = f' stroke="{stroke}" stroke-width="{sw}"' if stroke else ""
        self.add(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r:.2f}" fill="{fill}"{s}/>')

    def path(self, d, fill="none", stroke=None, sw=2, dash=None, cap="round"):
        s = (f' stroke="{stroke}" stroke-width="{sw}" stroke-linejoin="round" stroke-linecap="{cap}"') if stroke else ""
        s += f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<path d="{d}" fill="{fill}"{s}/>')

    def line(self, x1, y1, x2, y2, color=INK, sw=2, dash=None, cap="butt"):
        self.path(f"M{x1:.2f} {y1:.2f}L{x2:.2f} {y2:.2f}", stroke=color, sw=sw, dash=dash, cap=cap)

    def text(self, markup, x, y, size=BODY, weight=400, color=INK, anchor="l", italic=False):
        """Typst markup with the baseline at y. anchor: l, c or r. Returns the width."""
        w, body, symbols = _typeset(markup, weight, italic)
        k = size / 20
        self.symbols.update(symbols)
        x0 = x - {"l": 0, "c": 0.5, "r": 1}[anchor] * w * k
        self.add(f'<g transform="translate({x0:.2f} {y - 26 * k:.2f}) scale({k:.4f})">'
                 + body.replace("#000000", color) + "</g>")
        return w * k

    def image(self, a, x, y, size, frame=RULE, sw=1.5):
        """Square image, enlarged without interpolation."""
        n = a.shape[0]
        up = size * self.px / n
        up = int(up) if abs(up - round(up)) < 1e-6 and up >= 1 else max(1, round(512 / n))
        buf = io.BytesIO()
        Image.fromarray(np.repeat(np.repeat(a, up, 0), up, 1)).save(buf, "PNG", optimize=True)
        b = base64.b64encode(buf.getvalue()).decode()
        self.add(f'<image x="{x:.2f}" y="{y:.2f}" width="{size}" height="{size}" href="data:image/png;base64,{b}"/>')
        if frame:
            self.rect(x - sw / 2, y - sw / 2, size + sw, size + sw, stroke=frame, sw=sw)

    def arrow(self, pts, color=INK, sw=3, head=12, dash=None, upto=1.0, tip=True):
        """Polyline with rounded corners and a filled head. upto < 1 draws the first part of it."""
        pts = cut([tuple(map(float, p)) for p in pts], upto)
        if len(pts) < 2:
            return
        (x0, y0), (x1, y1) = pts[-2], pts[-1]
        d = math.hypot(x1 - x0, y1 - y0)
        ux, uy = (x1 - x0) / d, (y1 - y0) / d
        end = (x1 - ux * min(head * 0.8, d), y1 - uy * min(head * 0.8, d)) if tip else (x1, y1)
        self.path(rounded([*pts[:-1], end], 14), stroke=color, sw=sw, dash=dash, cap="butt")
        if tip:
            hw = head * 0.52
            self.path(f"M{x1:.2f} {y1:.2f}L{x1 - ux * head - uy * hw:.2f} {y1 - uy * head + ux * hw:.2f}"
                      f"L{x1 - ux * head + uy * hw:.2f} {y1 - uy * head - ux * hw:.2f}Z", fill=color)

    # components used in several figures
    def generator(self, x, y, w=120, h=96, label="$G$", active=False, color=GEN, fill=GEN_FILL, size=36):
        """Hourglass symbol (encoder and decoder) centred at (x, y)."""
        a, b, k = w / 2, h / 2, h * 0.30
        self.path(f"M{x - a} {y - b}L{x} {y - k}L{x + a} {y - b}L{x + a} {y + b}L{x} {y + k}L{x - a} {y + b}Z",
                  fill=mix(fill, color, 0.18) if active else fill, stroke=color, sw=3 if active else 2.5)
        self.text(label, x, y + size * 0.32, size, color=color, anchor="c")

    def chip(self, h, x, y, size=30, r=6, frame=INK):
        """Colour swatch of hue h centred at (x, y)."""
        self.rect(x - size / 2, y - size / 2, size, size, r, fill=hue_color(h), stroke=frame, sw=2)

    def svg(self):
        defs = "".join(f'<symbol id="{k}" overflow="visible">{v}</symbol>' for k, v in sorted(self.symbols.items()))
        return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" width="{self.w}" '
                f'height="{self.h}"><defs>{defs}</defs>{"".join(self.parts)}</svg>')

    def save(self, name, png_width=None):
        """Writes docs/assets/<name>.svg, .pdf and .png."""
        s = self.svg()
        base = ASSETS / name
        base.with_suffix(".svg").write_text(s, "utf-8")
        base.with_suffix(".png").write_bytes(raster(s, png_width or 2 * self.w))
        page = (f'#set page(width: {self.w * 0.75}pt, height: {self.h * 0.75}pt, margin: 0pt)\n'
                f'#image("{name}.svg", width: 100%)')
        base.with_suffix(".pdf").write_bytes(typst.compile(page.encode(), root=str(ASSETS), format="pdf"))
        print(name, " ".join(f"{e} {base.with_suffix(e).stat().st_size / 1e3:.0f} kB" for e in (".svg", ".pdf", ".png")))


def raster(svg: str, width: int) -> bytes:
    return bytes(resvg_py.svg_to_bytes(svg_string=svg, width=int(width), skip_system_fonts=True))


def length(pts):
    return sum(math.dist(p, q) for p, q in zip(pts, pts[1:]))


def cut(pts, f):
    """First fraction f of a polyline."""
    if f >= 1:
        return pts
    left, out = length(pts) * max(f, 0), [pts[0]]
    for p, q in zip(pts, pts[1:]):
        d = math.dist(p, q)
        if d >= left:
            if left > 0.5:
                out.append((p[0] + (q[0] - p[0]) * left / d, p[1] + (q[1] - p[1]) * left / d))
            break
        out.append(q)
        left -= d
    return out


def along(pts, f):
    """Point at fraction f of a polyline."""
    pts = [tuple(map(float, p)) for p in pts]
    return pts[-1] if f >= 1 else (cut(pts, f)[-1] if f > 0 else pts[0])


def rounded(pts, r):
    d = f"M{pts[0][0]:.2f} {pts[0][1]:.2f}"
    for a, b, c in zip(pts, pts[1:], pts[2:]):
        la, lc = math.dist(a, b), math.dist(b, c)
        k = min(r, la / 2, lc / 2)
        p = [b[i] + (a[i] - b[i]) * k / max(la, 1e-9) for i in (0, 1)]
        q = [b[i] + (c[i] - b[i]) * k / max(lc, 1e-9) for i in (0, 1)]
        d += f"L{p[0]:.2f} {p[1]:.2f}Q{b[0]:.2f} {b[1]:.2f} {q[0]:.2f} {q[1]:.2f}"
    return d + f"L{pts[-1][0]:.2f} {pts[-1][1]:.2f}"


# ---- animation ----
def ramp(t, start, dur):
    """0 before start, 1 after start + dur, smooth in between."""
    f = min(max((t - start) / dur, 0), 1)
    return f * f * f * (f * (6 * f - 15) + 10)


def _frame(args):
    svg, size = args
    im = Image.open(io.BytesIO(raster(svg, size))).convert("RGB")
    return np.asarray(im)


def _pack(a):
    a = a.reshape(-1, 3).astype(np.uint32)
    return a[:, 0] << 16 | a[:, 1] << 8 | a[:, 2]


def _nearest(colors, centres):
    return np.concatenate([((colors[i:i + 4000, None] - centres[None]) ** 2).sum(-1).argmin(1)
                           for i in range(0, len(colors), 4000)])


def _quantize(frames):
    """Palette images of one scene (list of RGB arrays) with a common palette, and the colour errors.

    k-means on the colours that occur, weighted by the square root of their frequency. No dithering, so
    pixels that do not change keep exactly the same colour.
    """
    packed = [_pack(f) for f in frames]
    colors, counts = np.unique(np.concatenate(packed), return_counts=True)
    rgb = np.stack([colors >> 16, colors >> 8 & 255, colors & 255], 1).astype(np.float32)
    w = np.sqrt(counts.astype(np.float64))
    keep = np.argsort(-counts)[:min(255, len(colors))]
    if len(colors) <= 255:
        centres = rgb
    else:
        fixed = rgb[keep[:16]]  # flat areas and text colours stay exact
        centres, d = fixed, ((rgb[:, None] - fixed[None]) ** 2).sum(-1).min(1)
        rng = np.random.default_rng(0)
        for _ in range(255 - len(fixed)):
            c = rgb[rng.choice(len(rgb), p=w * d / (w * d).sum())]
            centres = np.vstack([centres, c])
            d = np.minimum(d, ((rgb - c) ** 2).sum(-1))
        for _ in range(12):
            lab = _nearest(rgb, centres)
            n = np.bincount(lab, w, len(centres))
            new = np.stack([np.bincount(lab, w * rgb[:, i], len(centres)) for i in range(3)], 1)
            ok = n > 0
            ok[:len(fixed)] = False
            centres[ok] = (new[ok] / n[ok, None]).astype(np.float32)
    centres = centres.round().clip(0, 255)
    lab = _nearest(rgb, centres).astype(np.uint8)
    err = np.abs(rgb - centres[lab]).max(1)
    pal = centres.astype(np.uint8).reshape(-1).tolist()
    out = []
    for f, p in zip(frames, packed):
        q = Image.fromarray(lab[np.searchsorted(colors, p)].reshape(f.shape[:2]), "P")
        q.putpalette(pal)
        out.append(q)
    return out, float((err * counts).sum() / counts.sum()), float(err.max())


def _image_block(a):
    """LZW data of an index array, taken from a single-frame GIF written by Pillow."""
    im = Image.fromarray(a, "P")
    im.putpalette([v for i in range(256) for v in (i, i, i)])
    buf = io.BytesIO()
    im.save(buf, "GIF", optimize=False, interlace=0)
    b = buf.getvalue()
    i = 13 + 3 * 2 ** ((b[10] & 7) + 1)
    while b[i] == 0x21:  # skip extensions
        i += 2
        while b[i]:
            i += b[i] + 1
        i += 1
    assert b[i] == 0x2C and not b[i + 9] & 0xC0  # no palette, not interlaced
    return b[i + 10:b.rindex(b";")]


def write_gif(path, frames, ms, scenes):
    """frames: RGB arrays; ms: duration of each; scenes: index of the first frame of every scene.

    Each frame stores only the rectangle that changed, and unchanged pixels inside it as transparent.
    """
    parts = [frames[a:b] for a, b in zip(scenes, [*scenes[1:], len(frames)])]
    with ProcessPoolExecutor(8) as pool:
        res = list(pool.map(_quantize, parts))
        blocks, meta = [], []
        for r in res:
            prev = None
            for q in r[0]:
                lab = np.asarray(q)
                y0, x0, h, w = 0, 0, *lab.shape
                out = lab
                if prev is not None:
                    same = lab == prev
                    ys, xs = np.flatnonzero(~same.all(1)), np.flatnonzero(~same.all(0))
                    if len(ys):
                        y0, x0, h, w = ys[0], xs[0], ys[-1] - ys[0] + 1, xs[-1] - xs[0] + 1
                    else:
                        h = w = 1
                    out = np.where(same, 255, lab).astype(np.uint8)[y0:y0 + h, x0:x0 + w].copy()
                blocks.append(out)
                pal = (q.getpalette() + [0] * 768)[:768]
                meta.append((x0, y0, w, h, bytes(pal)))
                prev = lab
        data = list(pool.map(_image_block, blocks, chunksize=8))
    u16 = lambda v: int(v).to_bytes(2, "little")
    H, W = frames[0].shape[:2]
    with open(path, "wb") as f:
        f.write(b"GIF89a" + u16(W) + u16(H) + b"\xf7\x00\x00" + meta[0][4])
        f.write(b"\x21\xff\x0bNETSCAPE2.0\x03\x01\x00\x00\x00")
        for (x, y, w, h, pal), d, t in zip(meta, data, ms):
            own = pal != meta[0][4]
            f.write(b"\x21\xf9\x04\x05" + u16(round(t / 10)) + b"\xff\x00\x2c" + u16(x) + u16(y) + u16(w) + u16(h)
                    + (b"\x87" + pal if own else b"\x00") + d)
        f.write(b";")
    with Image.open(path) as g:  # decode the file and compare it with what it should show
        assert g.n_frames == len(frames)
        for i, q in enumerate(q for r in res for q in r[0]):
            g.seek(i)
            assert np.array_equal(np.asarray(g.convert("RGB")), np.asarray(q.convert("RGB"))), f"{path}: frame {i}"
    return max(r[1] for r in res), max(r[2] for r in res)


def animate(name, draw, seconds, width, gif_width=None, fps=20, scenes=(0,), still=None):
    """draw(t) returns the Canvas at time t. Writes <name>.gif and <name>.mp4 (and <name>_still.png).

    scenes: start times in seconds of the parts of the GIF that get their own palette. Repeated frames
    are merged into one longer frame.
    """
    n = round(seconds * fps)
    svgs = [draw(i / fps).svg() for i in range(n)]
    unique = list(dict.fromkeys(svgs))
    gw = gif_width or width
    with ProcessPoolExecutor(8) as pool:
        full = dict(zip(unique, pool.map(_frame, [(s, width) for s in unique], chunksize=4)))
        small = full if gw == width else dict(zip(unique, pool.map(_frame, [(s, gw) for s in unique], chunksize=4)))
    h, w = full[unique[0]].shape[:2]
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-vf",
           "pad=ceil(iw/2)*2:ceil(ih/2)*2,scale=out_color_matrix=bt709:out_range=tv", "-c:v", "libx264", "-crf", "16",
           "-preset", "slow", "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709",
           "-color_trc", "bt709", "-movflags", "+faststart", str(ASSETS / f"{name}.mp4")]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for s in svgs:
        p.stdin.write(full[s].tobytes())
    p.stdin.close()
    if p.wait():
        raise RuntimeError("ffmpeg failed")
    marks = {round(s * fps) for s in scenes}
    frames, ms, starts, last = [], [], [], None
    for i, s in enumerate(svgs):
        if s == last and i not in marks:
            ms[-1] += 1000 // fps
            continue
        if i in marks:
            starts.append(len(frames))
        frames.append(small[s])
        ms.append(1000 // fps)
        last = s
    mean, worst = write_gif(ASSETS / f"{name}.gif", frames, ms, starts)
    if still is not None:
        (ASSETS / f"{name}_still.png").write_bytes(raster(draw(still).svg(), width))
    print(f"{name}: {n} frames ({len(frames)} in the GIF), {w}x{h},",
          " ".join(f"{e} {(ASSETS / f'{name}.{e}').stat().st_size / 1e6:.2f} MB" for e in ("gif", "mp4")),
          f"GIF colour error {mean:.2f} mean, {worst:.0f} max of 255")
