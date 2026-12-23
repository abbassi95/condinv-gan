"""Image comparisons: docs/assets/comparison.* and docs/assets/failures.*"""

from viz import *

im, nu = load()


def scale(c, x, y, w=150):
    """Grey scale of the error maps."""
    n = 40
    for i in range(n):
        v = round(255 - (255 - 28) * i / (n - 1))
        c.rect(x + w * i / n, y, w / n + 0.6, 14, fill=f"#{v:02x}{v:02x}{v:02x}")
    c.rect(x, y, w, 14, stroke=RULE, sw=1.5)
    c.text("0", x - 10, y + 14, SMALL, color=INK2, anchor="r")
    c.text(f"{ERR_MAX} or more", x + w + 10, y + 14, SMALL, color=INK2)


def crop_of(core, n=20):
    """Corner of an n x n window on the upper left edge of the object."""
    ys, xs = np.nonzero(core)
    y = int(np.clip(ys.min() - 4, 0, 64 - n))
    row = np.nonzero(core[min(y + n // 2 + 4, 63)])[0]
    x = int(np.clip((row.min() if len(row) else xs.min()) - 5, 0, 64 - n))
    return y, x, n


def comparison():
    d, S, g = nu["percentiles"], 140, 10
    X0, Y0 = 206, 108
    W, H = X0 + 9 * S + 8 * g + 2 * 26 + 24, Y0 + 4 * (S + g) + 62
    c = Canvas(W, H)
    xs, x = [], X0
    for j in range(9):
        xs.append(x)
        x += S + g + (26 if j in (3, 6) else 0)
    for a, b, t in ((0, 3, "Test image, 64 x 64 pixels"), (4, 6, "Detail, 20 x 20 pixels"), (7, 8, "Error map")):
        c.text(t, xs[a], 36, BODY, 600)
        c.line(xs[a], 50, xs[b] + S, 50, INK, 2)
    for x, t, m in zip(xs, ("input", "baseline", "proposed", "ground truth", "baseline", "proposed", "ground truth", "baseline", "proposed"),
                       (0, 1, 2, 0, 1, 2, 0, 1, 2)):
        c.text(t, x, 88, BODY - 1, color=(INK, BASELINE, PROPOSED)[m])
    names = {10: ("low error", "10th percentile"), 50: ("typical", "median"), 90: ("high error", "90th percentile"),
             99: ("very high", "99th percentile")}
    for r in range(4):
        y = Y0 + r * (S + g)
        src, b, p, t = (im[f"percentiles/{k}"][r] for k in ("source", "baseline", "proposed", "real"))
        a, q = names[d["percentile"][r]]
        c.text(a, 24, y + 40, BODY, 600)
        c.text(q, 24, y + 70, SMALL, color=INK2)
        c.chip(d["hue"][r], 36, y + 104, 24, 4)
        c.text(HUE_NAMES[d["hue"][r]], 58, y + 112, SMALL, color=INK)
        cy, cx, n = crop_of(im["percentiles/core"][r])
        for j, a in enumerate((src, b, p, t)):
            c.image(a, xs[j], y, S)
            if j:
                k = S / 64
                c.rect(xs[j] + cx * k, y + cy * k, n * k, n * k, stroke=BG, sw=4)
                c.rect(xs[j] + cx * k, y + cy * k, n * k, n * k, stroke=INK, sw=2)
        for j, a in enumerate((b, p, t)):
            c.image(a[cy:cy + n, cx:cx + n], xs[4 + j], y, S)
        for j, (a, e) in enumerate(((b, d["mae_baseline"][r]), (p, d["mae_proposed"][r]))):
            c.image(error_map(a, t), xs[7 + j], y, S)
            c.text(f"{e:.1f}", xs[7 + j] + S - 8, y + S - 10, SMALL, 600, anchor="r")
    y = H - 34
    c.text("Rows: test requests ranked by the object error of the proposed model. Numbers: object MAE.", 24, y + 12, SMALL, color=INK2)
    c.text("grey levels", xs[7] - 62, y + 12, SMALL, color=INK2, anchor="r")
    scale(c, xs[7] - 26, y - 2, 130)
    c.save("comparison")


def failures():
    S, g = 172, 10
    W, X0, Y0 = 1480, 470, 86
    cases = [
        ("a", "No noise in the round trip", ("Cyan is never learned. A red output", "satisfies the round trip, and red is a", "stationary point of the hue loss."),
         "fail_nonoise", "out", 1, 5),
        ("b", "Training too long", ("The 1 px border, which no hue loss", "covers, turns back to red", "(baseline, 20 000 iterations)."), "fail_long", "out", 1, 7),
        ("c", "Hue loss up to the border", ("The colour spreads around the object", "(4000 iterations). The object MAE", "does not count these pixels."), "fail_fullmask", "out", 2, 7),
        ("d", "Proposed model, worst case", ("Largest object error of all 4800 test", "requests: the shading is lost and the", "outline stays reddish."), "fail_worst", "proposed", 0, 5),
    ]
    H = Y0 + len(cases) * (S + 22) + 34
    c = Canvas(W, H)
    xs = [X0 + j * (S + g + (18 if j == 0 else 0)) for j in range(5)]
    xs = [X0, *(X0 + S + 28 + j * (S + g) for j in range(3)), X0 + 4 * S + 3 * g + 46]
    for x, t in zip(xs, ("input", "generated", "ground truth", "error map", "detail")):
        c.text(t, x, Y0 - 20, BODY, 600)
    for r, (tag, title, lines, key, out, i, hue) in enumerate(cases):
        y = Y0 + r * (S + 22)
        c.text(tag, 24, y + 28, LEAD, 600)
        c.text(title, 60, y + 28, BODY + 1, 600)
        for k, s in enumerate(lines):
            c.text(s, 60, y + 62 + 28 * k, SMALL + 1, color=INK2)
        c.chip(hue, 73, y + S - 14, 24, 4)
        c.text(f"{HUE_NAMES[hue]} requested", 96, y + S - 6, SMALL + 1)
        src, a, t = im[f"{key}/source"][i], im[f"{key}/{out}"][i], im[f"{key}/real"][i]
        mask = np.abs(src.astype(int) - t).max(-1) > 32
        e = nu[key]["mae" if out == "out" else "mae_proposed"][i]
        cy, cx, n = crop_of(mask)
        for x, v in zip(xs, (src, a, t, error_map(a, t), a[cy:cy + n, cx:cx + n])):
            c.image(v, x, y, S)
        c.text(f"{e:.0f}", xs[3] + S - 8, y + S - 10, SMALL + 1, 600, anchor="r")
        k = S / 64
        c.rect(xs[1] + cx * k, y + cy * k, n * k, n * k, stroke=BG, sw=4)
        c.rect(xs[1] + cx * k, y + cy * k, n * k, n * k, stroke=INK, sw=2)
        if r:
            c.line(24, y - 11, W - 24, y - 11, HAIR, 1.5)
    c.text("Error maps in grey levels, numbers: object MAE", 60, H - 14, SMALL, color=INK2)
    scale(c, xs[2] + 20, H - 28, 150)
    c.save("failures")


if __name__ == "__main__":
    comparison()
    failures()
