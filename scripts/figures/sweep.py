"""docs/assets/hue_sweep.gif: baseline, proposed model and real image at each of the nine target hues."""

from plots import *

W, H, S, STEP = 1360, 800, 192, 1.4
N = 9
XS = [40 + j * (S + 14) + (32 if j > 3 else 0) for j in range(6)]
Y0, Y1 = 132, 132 + S + 14
D = nu["sweep"]
MEAN = {m: np.array(v).mean(0) for m, v in nu["per_hue_object_mae"].items()}


def draw(t):
    k, u = int(t // STEP) % N, t % STEP
    q, f = (k - 1) % N, ramp(u, 0, 0.35)
    c = Canvas(W, H)
    w = c.text("Requested hue", 40, 46, LEAD + 2, 600)
    c.chip(k + 1, 40 + w + 32, 36, 32)
    c.text(HUE_NAMES[k + 1], 40 + w + 60, 46, LEAD + 2, 600)
    for x, s, col in zip(XS, ("input", "baseline", "proposed", "ground truth", "baseline", "proposed"),
                         (INK, BASELINE, PROPOSED, INK, BASELINE, PROPOSED)):
        c.text(s, x, Y0 - 16, BODY, color=col)
    c.text("error map", XS[4], Y0 - 52, BODY, 600)
    c.line(XS[4] + 124, Y0 - 60, XS[5] + S, Y0 - 60, RULE, 2)
    for r, y in enumerate((Y0, Y1)):
        def panels(i):
            i += 9 * r
            b, p, g = (im[f"sweep/{m}"][i] for m in ("baseline", "proposed", "real"))
            return b, p, g, error_map(b, g), error_map(p, g)
        c.image(im["sweep/source"][9 * r], XS[0], y, S)
        for x, old, new in zip(XS[1:], panels(q), panels(k)):
            if f < 1:
                c.image(old, x, y, S)
            with c.group(clip=(x - 2, y - 2, (S + 4) * f, S + 4)):
                c.image(new, x, y, S)
        for x, m in zip(XS[4:], ("baseline", "proposed")):
            c.text(f"{D['mae_' + m][9 * r + k]:.0f}", x + S - 10, y + S - 12, BODY, 600, anchor="r")

    # error by hue, all test images
    ax = Axes(c, 96, Y1 + S + 64, W - 96 - 40, 138, (0.5, 9.5), (0, 32))
    tw = c.text("Object error by hue", 40, ax.y - 18, BODY, 600)
    c.text("MAE in grey levels, all test images, mean of three seeds", 40 + tw + 16, ax.y - 18, SMALL + 1, color=INK2)
    lx = W - 40
    for m in ("proposed", "baseline"):
        lw = text_width(NICE[m], SMALL + 1)
        c.text(NICE[m], lx, ax.y - 18, SMALL + 1, anchor="r")
        mark(c, lx - lw - 16, ax.y - 26, m, 8)
        lx -= lw + 50
    ax.yticks((0, 10, 20, 30))
    pos = ax.px(q + 1) + (ax.px(k + 1) - ax.px(q + 1)) * f
    c.rect(pos - 58, ax.y - 4, 116, ax.h + 50, 8, stroke=INK, sw=3)
    for h in range(1, 10):
        c.rect(ax.px(h) - 48, ax.y + ax.h + 14, 96, 22, 4, fill=hue_color(h))
        for m, dx in (("baseline", -16), ("proposed", 16)):
            mark(c, ax.px(h) + dx, ax.py(MEAN[m][h - 1]), m, 9)
    return c


if __name__ == "__main__":
    animate("hue_sweep", lambda t: draw((t + 0.5) % (N * STEP)), N * STEP, W, fps=20,
            scenes=[0] + [STEP * i + 0.9 for i in range(N)])
