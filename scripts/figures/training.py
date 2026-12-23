"""docs/assets/training.gif: outputs of the proposed model after every epoch, with its validation curves."""

from plots import *

T = nu["training"]
ITERS, HUES, SEL = T["iters"], T["hues"], T["selected"]
LOG = nu["log_selected"]
W, H, S, G, STEP, END = 1360, 710, 128, 8, 0.5, 3.0
X0, Y0 = 170, 122


def draw(t):
    k = min(int(t // STEP), len(ITERS) - 1)
    it = ITERS[k]
    c = Canvas(W, H)
    w = c.text(f"Epoch {k + 1}", 40, 50, TITLE, 600)
    c.text(f"of {len(ITERS)}, iteration {it}" + (", training stopped" if k == len(ITERS) - 1 else ""), 40 + w + 14, 50, LEAD, color=INK2)
    for j, h in enumerate(HUES):
        x = X0 + j * (S + G)
        c.chip(h, x + 14, Y0 - 22, 22, 4)
        c.text(HUE_NAMES[h], x + 32, Y0 - 14, SMALL + 1)
        for r in range(2):
            i = r * len(HUES) + j
            y = Y0 + r * (2 * S + G + 22)
            c.image(im["training/out"][k, i], x, y, S)
            c.image(im["training/real"][i], x, y + S + G, S)
    for r in range(2):
        y = Y0 + r * (2 * S + G + 22)
        c.text("generated", X0 - 16, y + S / 2 + 8, SMALL + 2, 600, PROPOSED, "r")
        c.text("real", X0 - 16, y + S + G + S / 2 + 8, SMALL + 2, color=INK2, anchor="r")

    ax_x, ax_w = 960, 360
    now = it / 1000
    for key, y, h, lim, ticks, fmt, title, sub in (
            ("val_tgt_obj_mae", 176, 170, (0, 80), (0, 20, 40, 60, 80), "{:g}", "Object error", "MAE against real images, evaluation only"),
            ("val_cond_loss", 452, 150, (0, .02), (0, .01, .02), "{:.2f}", "Selection criterion", "whole-object hue loss, no real target needed")):
        ax = Axes(c, ax_x, y, ax_w, h, (0, 12), lim)
        c.text(title, ax_x - 48, y - 50, BODY, 600)
        c.text(sub, ax_x - 48, y - 22, SMALL, color=INK2)
        ax.yticks(ticks, fmt)
        xs, ys = [q["iter"] / 1000 for q in LOG], [q[key] for q in LOG]
        c.line(ax.px(SEL / 1000), y, ax.px(SEL / 1000), y + h, INK2 if now * 1000 >= SEL else HAIR, 2, "6 5")
        with c.group(clip=(ax_x, y - 4, ax.px(now) - ax_x, h + 8)):
            ax.line(xs, ys, PROPOSED, 3)
        for a, b in zip(xs, ys):
            if a <= now and b <= lim[1]:
                mark(c, ax.px(a), ax.py(b), "proposed", 7)
        if now * 1000 >= SEL:
            b = ys[xs.index(SEL / 1000)]
            c.circle(ax.px(SEL / 1000), ax.py(b), 9, BG, INK, 3)
        c.line(ax.px(now), y, ax.px(now), y + h, PROPOSED, 2)
    ax.xticks(range(0, 13, 2), grid=False)
    c.text("iteration (thousands)", ax_x + ax_w / 2, y + h + 62, SMALL, anchor="c")
    if now * 1000 >= SEL:
        c.text(f"selected: {SEL}", ax.px(SEL / 1000) + 10, y + 24, SMALL, 600)
    return c


if __name__ == "__main__":
    n = len(ITERS) * STEP
    # start on the last epoch, so that the first frame shows a trained model
    animate("training", lambda t: draw((t + n) % (n + END)), n + END, W, fps=10,
            scenes=[0] + [END + STEP * i for i in range(0, len(ITERS), 2)])
