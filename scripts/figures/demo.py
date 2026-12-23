"""docs/assets/demo.gif: what the trained generator does, for two test images and six requested hues.

The images are network outputs and data set images as stored by collect.py. They are only uncovered or
faded against the empty frame, never blended with each other.
"""

from viz import *

W, H, S = 1360, 672, 320
XI, XG, XO, XR, Y = 40, 480, 600, 1000, 150
BEAT, N = 2.0, 6
CHIP_W, CHIP_Y, CHIP_H = 118, 562, 36
im, nu = load()
P = nu["demo"]


def chip_x(h):
    return 40 + CHIP_W / 2 if h == 0 else 190 + (h - 1) * (W - 40 - 190 - CHIP_W) / 8 + CHIP_W / 2


def slot(c, a, x, shown, alpha):
    """Image uncovered from left to right (shown) or fading out (alpha)."""
    c.rect(x, Y, S, S, fill=PANEL)
    if a is not None and shown > 0 and alpha > 0:
        with c.group(alpha, clip=(x, Y, S * shown, S)):
            c.image(a, x, Y, S, frame=None)
        if shown < 1:
            c.line(x + S * shown, Y, x + S * shown, Y + S, INK, 2.5)
    c.rect(x - 1, Y - 1, S + 2, S + 2, stroke=RULE, sw=2)


def draw(t):
    k, u = int(t // BEAT) % N, t % BEAT
    prev = (k - 1) % N
    h, h0 = P["hue"][k], P["hue"][prev]
    new_input = P["tid"][k] != P["tid"][prev]
    c = Canvas(W, H)
    c.text("Trained on red objects only, asked for colours it was never shown", W / 2, 60, 42, 600, anchor="c")
    for x, a, b in ((XI, "Input", "$x$"), (XO, "Generated", "$G(x, c)$"), (XR, "Ground truth", "")):
        w = c.text(a, x, Y - 18, LEAD, 600)
        if b:
            c.text(b, x + w + 12, Y - 18, LEAD, color=INK2)

    # input
    if new_input and u < 0.6:
        slot(c, im["demo/source"][k], XI, ramp(u, 0.15, 0.45), 1)
    else:
        slot(c, im["demo/source"][k], XI, 1, 1)
    # outputs
    fade = 1 - ramp(u, 0, 0.3)
    for key, x, start in (("proposed", XO, 1.0), ("real", XR, 1.25)):
        if u < 0.35:
            slot(c, im[f"demo/{key}"][prev], x, 1, fade)
        else:
            slot(c, im[f"demo/{key}"][k], x, ramp(u, start, 0.4), 1)
    c.text("test image", XI, Y + S + 34, SMALL + 2, color=INK2)
    if u >= 1.4:
        c.text(f"object error {P['mae_proposed'][k]:.0f} of 255 grey levels", XO, Y + S + 34, SMALL + 2, color=INK2)
    c.text("not used in training", XR, Y + S + 34, SMALL + 2, color=INK2)

    # request: marker on the hue row, line to the generator
    mx = chip_x(h0) + (chip_x(h) - chip_x(h0)) * ramp(u, 0, 0.45)
    gy, bus = Y + S / 2, 530
    route = [(mx, CHIP_Y - 8), (mx, bus), (XG, bus), (XG, gy + 64)]
    if abs(mx - XG) < 30:
        route = [(XG, CHIP_Y - 8), (XG, gy + 64)]
    c.arrow(route, INK2, 3, 14)
    settled = u >= 0.45
    c.text("request $c$", XG + 14, gy + 130, SMALL + 2, color=INK2)
    for j in range(10):
        x = chip_x(j) - CHIP_W / 2
        c.rect(x, CHIP_Y, CHIP_W, CHIP_H, 4, fill=hue_color(j))
    c.rect(mx - CHIP_W / 2 - 6, CHIP_Y - 6, CHIP_W + 12, CHIP_H + 12, 8, stroke=INK, sw=4)
    ly = CHIP_Y + CHIP_H + 34
    c.text("in training", chip_x(0), ly, SMALL + 2, 600, anchor="c")
    c.line(190, ly - 7, 470, ly - 7, RULE, 2)
    c.line(W - 320, ly - 7, W - 40, ly - 7, RULE, 2)
    c.text("no training image shows an object in these colours", (190 + W - 40) / 2, ly, SMALL + 2, 600, anchor="c")

    # generator and flow
    c.arrow([(XI + S + 10, gy), (XG - 66, gy)], INK, 3.5, 15)
    c.arrow([(XG + 66, gy), (XO - 10, gy)], INK, 3.5, 15)
    c.generator(XG, gy, 120, 104, active=0.85 <= u < 1.25)
    c.text("trained", XG, gy - 92, SMALL + 2, color=INK2, anchor="c")
    c.text("generator", XG, gy - 66, SMALL + 2, color=INK2, anchor="c")
    if settled and u < 0.95:
        f = ramp(u, 0.45, 0.5)
        x, y = along(route, f)
        c.circle(x, y, 11, hue_color(h), INK, 2.5)
        x, y = along([(XI + S + 10, gy), (XG - 66, gy)], f)
        c.circle(x, y, 9, hue_color(0), INK, 2.5)
    if 0.95 <= u < 1.1:
        x, y = along([(XG + 66, gy), (XO - 10, gy)], (u - 0.95) / 0.15)
        c.circle(x, y, 9, hue_color(h), INK, 2.5)
    return c


if __name__ == "__main__":
    # the loop starts on a finished example, so a viewer that shows only the first frame gets a full one
    animate("demo", lambda t: draw((t + 1.75) % (N * BEAT)), N * BEAT, W,
            scenes=[0] + [0.25 + 0.35 + BEAT * i for i in range(N)])
