"""Quantitative figures: docs/assets/results.* and docs/assets/selection.*"""

from viz import *

NICE = {"baseline": "Baseline", "proposed": "Proposed", "hsv": "HSV simulator"}
COLOR = {"baseline": BASELINE, "proposed": PROPOSED, "hsv": REFERENCE}
im, nu = load()


class Axes:
    """Linear axes on a canvas."""

    def __init__(self, c, x, y, w, h, xlim, ylim):
        self.c, self.x, self.y, self.w, self.h, self.xlim, self.ylim = c, x, y, w, h, xlim, ylim

    def px(self, v):
        return self.x + (v - self.xlim[0]) / (self.xlim[1] - self.xlim[0]) * self.w

    def py(self, v):
        return self.y + self.h - (v - self.ylim[0]) / (self.ylim[1] - self.ylim[0]) * self.h

    def xticks(self, ticks, fmt="{:g}", grid=True, labels=True):
        for v in ticks:
            if grid:
                self.c.line(self.px(v), self.y, self.px(v), self.y + self.h, HAIR, 1.5)
            if labels:
                self.c.text(fmt.format(v), self.px(v), self.y + self.h + 30, SMALL, color=INK2, anchor="c")

    def yticks(self, ticks, fmt="{:g}", labels=True):
        for v in ticks:
            self.c.line(self.x, self.py(v), self.x + self.w, self.py(v), HAIR, 1.5)
            if labels:
                self.c.text(fmt.format(v), self.x - 12, self.py(v) + 7, SMALL, color=INK2, anchor="r")

    def line(self, xs, ys, color, sw=3):
        self.c.path("M" + "L".join(f"{self.px(a):.2f} {self.py(b):.2f}" for a, b in zip(xs, ys)), stroke=color, sw=sw)

    def dot(self, a, b, color, r=8, fill=None):
        self.c.circle(self.px(a), self.py(b), r + 1.5, BG)
        self.c.circle(self.px(a), self.py(b), r - 1, fill or color, color, 2.5)


def mark(c, x, y, method, r=8):
    """Marker of a method: circle, square (baseline) or diamond (simulator), readable without colour."""
    col = COLOR[method]
    if method == "proposed":
        c.circle(x, y, r, col, BG, 2)
    elif method == "baseline":
        c.rect(x - r * .88, y - r * .88, r * 1.76, r * 1.76, 1, fill=col, stroke=BG, sw=2)
    else:
        k = r * 1.2
        c.path(f"M{x} {y - k}L{x + k} {y}L{x} {y + k}L{x - k} {y}Z", fill=col, stroke=BG, sw=2)


def results():
    res = json.loads((ROOT / "outputs/test_eval_retrained.json").read_text())
    hsv = json.loads((ROOT / "outputs/test_eval_hsv.json").read_text())
    get = lambda m, k: [r[k] for r in res if ("l2" in r["run"]) == (m == "proposed")]
    W, H = 1480, 900
    c = Canvas(W, H)
    panels = [("Object", "val_tgt_obj_mae", "obj", 24, (0, 10, 20), 1), ("Object edge", "val_tgt_edge_mae", "edge", 72, (0, 30, 60), 1),
              ("Whole image", "val_tgt_img_mae", "img", 4, (0, 2, 4), 2), ("Shading", "val_shading_corr", "shade", 1, (0, .5, 1), 2)]
    c.text("a", 24, 44, LEAD, 600)
    c.text("Error on the test split", 60, 44, LEAD, 600)
    c.text("one marker per seed, number: mean", 60 + text_width("Error on the test split", LEAD, 600) + 18, 44, SMALL + 1, color=INK2)
    x0, gap, pw, y0, ph = 218, 52, 268, 142, 210
    rows = {"proposed": .19, "baseline": .51, "hsv": .83}
    for m, f in rows.items():
        c.text(NICE[m], x0 - 24, y0 + ph * f + 8, BODY, 600 if m == "proposed" else 400, anchor="r")
    for i, (title, k, kh, top, ticks, nd) in enumerate(panels):
        ax = Axes(c, x0 + i * (pw + gap), y0, pw, ph, (0, top), (0, 1))
        c.text(title, ax.x, y0 - 44, BODY, 600)
        c.text("correlation, higher is better" if kh == "shade" else "MAE, lower is better", ax.x, y0 - 15, SMALL, color=INK2)
        ax.xticks(ticks)
        c.line(ax.x, y0, ax.x, y0 + ph, RULE, 2)
        for m, f in rows.items():
            v = get(m, k) if m != "hsv" else [hsv[kh]]
            y, mean = y0 + ph * f, float(np.mean(v))
            for s, e in enumerate(v):
                mark(c, ax.px(e), y + ((s - 1) * 11 if len(v) > 1 else 0), m, 7)
            right = ax.px(max(v)) + 16
            lab = f"{mean:.{nd}f}"
            tw = text_width(lab, SMALL + 2, 600)
            left = right + tw > ax.x + pw + 12
            c.rect((ax.px(min(v)) - 18 - tw) if left else right - 3, y - 14, tw + 6, 28, fill=BG)
            if left:
                c.text(lab, ax.px(min(v)) - 16, y + 8, SMALL + 2, 600, anchor="r")
            else:
                c.text(lab, right, y + 8, SMALL + 2, 600)

    # per hue
    yb = 474
    c.text("b", 24, yb, LEAD, 600)
    w = c.text("Object error by requested hue", 60, yb, LEAD, 600)
    c.text("MAE in grey levels (0 to 255), all 4800 test images per hue, one marker per seed", 60 + w + 18, yb, SMALL + 1, color=INK2)
    ax = Axes(c, 96, yb + 36, W - 96 - 256, 300, (0.5, 9.5), (0, 32))
    ax.yticks((0, 10, 20, 30))
    ph_ = {m: np.array(v) for m, v in nu["per_hue_object_mae"].items()}
    for h in range(1, 10):
        c.rect(ax.px(h) - 34, ax.y + ax.h + 14, 68, 16, 3, fill=hue_color(h))
        c.text(HUE_NAMES[h], ax.px(h), ax.y + ax.h + 60, SMALL, color=INK, anchor="c")
        for m, dx in (("baseline", -26), ("proposed", 26), ("hsv", 0)):
            v = ph_[m][:, h - 1]
            for s, e in enumerate(v):
                mark(c, ax.px(h) + dx + (13 * (s - 1) if len(v) > 1 else 0), ax.py(e), m, 7)
    lx = ax.x + ax.w + 34
    for i, m in enumerate(("baseline", "proposed", "hsv")):
        mark(c, lx, ax.y + 24 + 38 * i, m, 9)
        c.text(NICE[m], lx + 22, ax.y + 32 + 38 * i, BODY - 1, 600 if m == "proposed" else 400)
    for i, s in enumerate(("The baseline is slightly", "better for orange and", "magenta, the two hues", "closest to red.")):
        c.text(s, lx - 8, ax.y + 180 + 28 * i, SMALL, color=INK2)
    c.save("results")


def selection():
    W, H = 1480, 790
    c = Canvas(W, H)
    pw, x0, gap = 610, 130, 90
    rows = [("val_cond_loss", 104, 230, (0, .016), (0, .005, .01, .015)), ("val_tgt_obj_mae", 432, 240, (12, 28), (12, 16, 20, 24, 28))]
    for j, m in enumerate(("baseline", "proposed")):
        x = x0 + j * (pw + gap)
        mark(c, x + 9, 34, m, 9)
        c.text(NICE[m], x + 28, 43, LEAD, 600)
        for k, y, h, lim, ticks in rows:
            ax = Axes(c, x, y, pw, h, (2, 20), lim)
            ax.yticks(ticks, "{:.3f}" if k == "val_cond_loss" else "{:g}", labels=j == 0)
            ax.xticks(range(2, 21, 2), grid=False, labels=k != "val_cond_loss")
            for s, recs in enumerate(nu["log_long"][m].values()):
                r = [q for q in recs if q["iter"] >= 2000]
                xs, ys = np.array([q["iter"] / 1000 for q in r]), np.array([q[k] for q in r])
                with c.group(clip=(x - 2, y - 2, pw + 4, h + 4)):
                    ax.line(xs, ys, COLOR[m], 2.5)
                b = int(np.argmin([q["val_cond_loss"] for q in r]))
                c.circle(ax.px(xs[b]), ax.py(ys[b]), 9, BG, INK, 3)
            if j == 0:
                t = "Selection criterion" if k == "val_cond_loss" else "Object error"
                sub = "whole-object hue loss, needs red images only" if k == "val_cond_loss" else "MAE against real target images, for evaluation only"
                w = c.text(t, x, y - 20, BODY, 600)
                c.text(sub, x + w + 14, y - 20, SMALL, color=INK2)
        c.text("iteration (thousands)", x + pw / 2, H - 50, SMALL + 1, anchor="c")
    c.circle(x0 + 9, H - 17, 8, BG, INK, 3)
    c.text("selected checkpoint: lowest criterion.  One line per seed, validation images, runs of 20 000 iterations.", x0 + 28, H - 10,
           SMALL, color=INK2)
    c.save("selection")


if __name__ == "__main__":
    results()
    selection()
