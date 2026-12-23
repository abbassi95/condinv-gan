"""docs/assets/overview.svg, .pdf, .png: one training step of the generator, as in condinv/train.py.

diagram() is also used by method.py, which lights up the same parts one after the other.
"""

from viz import *

W, H, I = 1600, 1190, 116
CX, CG1, CY, CG2, CO, CD = 98, 300, 500, 760, 985, 1222  # columns: x, G, y, G, output, D
R1, R2, R3, R4, R5, R6 = 130, 300, 505, 710, 890, 1065  # rows
im, nu = load()
ST = nu["step"]
C, B = ST["hue"], ST["second_hue"]

# connectors: id -> points
NET = {
    "x_g1": [(CX + 66, R3), (CG1 - 58, R3)], "g1_y": [(CG1 + 58, R3), (CY - 66, R3)],
    "y_n1": [(CY, R3 + 66), (CY, R4 - 66)], "n1_g": [(CY + 66, R4), (CG2 - 58, R4)],
    "g_back": [(CG2 + 58, R4), (CO - 66, R4)], "back_d": [(CO + 66, R4), (CD - 46, R4)],
    "y_n2": [(CY, R3 - 66), (CY, R2 + 66)], "n2_g": [(CY + 66, R2), (CG2 - 58, R2)],
    "g_two": [(CG2 + 58, R2), (CO - 66, R2)],
    "x_gd": [(CX, R3 - 66), (CX, R1), (CG2 - 58, R1)], "g_dir": [(CG2 + 58, R1), (CO - 66, R1)],
    "x_gi": [(CX, R3 + 100), (CX, R5), (CG2 - 58, R5)], "g_id": [(CG2 + 58, R5), (CO - 66, R5)],
    "id_d": [(CO + 66, R5), (CD - 46, R5)], "real_d": [(CO + 66, R6), (CD - 46, R6)],
    "dir_l": [(CO + 66, R1), (1130, R1), (1130, (R1 + R2) / 2), (1178, (R1 + R2) / 2)],
    "two_l": [(CO + 66, R2), (1130, R2), (1130, (R1 + R2) / 2), (1178, (R1 + R2) / 2)],
    "y_l": [(CY + 66, R3), (632, R3)],
    "d_adv": [(CD + 46, R4 + 60), (1322, R4 + 60)], "d_d": [(CD + 46, R6 - 40), (1322, R6 - 40)],
}
# gradient markers: connector, fraction along it, offset of the marker from the line
GRADS = [("y_l", .5), ("g1_y", .45), ("y_n1", .5), ("n1_g", .45), ("g_back", .45), ("back_d", .45), ("y_n2", .5),
         ("n2_g", .45), ("g_two", .45), ("g_id", .45), ("id_d", .45), ("d_adv", .4), ("two_l", .12)]


def loss_card(c, x, y, w, h, title, name, formula, weight, note=None, value=None, color=LOSS, fill=LOSS_FILL):
    c.rect(x, y, w, h, 10, fill=fill, stroke=color, sw=1.8)
    tw = c.text(name, x + 16, y + 34, BODY + 2, color=color)
    c.text(title, x + 16 + tw + 12, y + 34, SMALL + 1, 600)
    if formula:
        c.text(formula, x + 16, y + 68, SMALL + 1)
    if weight:
        c.text(weight, x + w - 14, y + h - 12, SMALL - 1, color=INK2, anchor="r")
    if note:
        c.text(note, x + 16, y + h - 12, SMALL - 1, color=INK2)
    if value:
        c.text(value, x + 16, y + h - 12, SMALL + 1, 600, color=color)


def diagram(c, p=lambda k: 1.0, a=lambda k: 1.0, active=(), grad=1.0):
    """p: progress of an element from 0 (only outlined) to 1; a: its opacity; grad: gradient markers."""

    def connector(k, color=INK, dash=None, tip=True):
        with c.group(a(k)):
            if p(k) < 1:
                c.arrow(NET[k], HAIR, 3, 14, dash, tip=tip)
            if p(k) > 0:
                c.arrow(NET[k], color, 3, 14, dash, upto=p(k), tip=tip)

    def picture(k, arr, x, y, frame=INK, label=None, side=None):
        with c.group(a(k)):
            x0, y0 = x - I / 2, y - I / 2
            c.rect(x0, y0, I, I, fill=PANEL)
            if p(k) > 0:
                with c.group(1, clip=(x0, y0, I * p(k), I)):
                    c.image(arr, x0, y0, I, frame=None)
            c.rect(x0 - 1.5, y0 - 1.5, I + 3, I + 3, stroke=frame if p(k) >= 1 else RULE, sw=3)
            if label:
                dx, dy, anchor = side
                c.text(label, x + dx, y + dy, BODY + 2, anchor=anchor)

    def gen(k, x, y, hue, label, frozen=False):
        with c.group(a(k)):
            c.generator(x, y, 112, 84, active=k in active, color=INK2 if frozen else GEN,
                        fill=PANEL if frozen else GEN_FILL, size=32)
            c.line(x, y - 58, x, y - 34, INK2, 2.5)
            c.chip(hue, x, y - 70, 28, 5)
            c.text(label, x + 24, y - 62, SMALL + 3)

    # row headings
    def heading(k, x, y, title, *lines):
        with c.group(a(k)):
            c.text(title, x, y, BODY, 600)
            for i, s in enumerate(lines):
                c.text(s, x, y + 29 * (i + 1), SMALL, color=INK2)

    heading("h_path", 176, R2 - 34, "Path consistency", "going over $c$ must give", "the same result for $b$")
    heading("h_back", 176, R4 - 34, "Round trip", "to $c$ and back to red", "must return $x$")
    heading("h_id", 176, R5 - 52, "Identity")
    with c.group(a("h_id")):
        c.text("red requested (25% of the batch)", 176, R5 - 20, SMALL, color=INK2)

    # pass 1
    with c.group(a("x")):
        c.text("$x$", CX, R3 + 92, BODY + 2, anchor="c")
    picture("x", im["step/x"], CX, R3)
    connector("x_g1")
    gen("g1", CG1, R3, C, "$c$")
    connector("g1_y")
    picture("y", im["step/y"], CY, R3, GEN, "$y$", (-72, -34, "r"))

    # condition losses
    connector("y_l", LOSS)
    with c.group(a("cond")):
        c.text("Condition enforcement", 640, R3 - 82, BODY, 600)
        c.text("measured on $y$ by fixed functions, no real image of colour $c$ needed", 912, R3 - 82, SMALL, color=INK2)
    cards = [("hue", '$cal(L)_"hue"$', "hue", '$1 - cos(h_y - h_c)$'), ("chroma", '$cal(L)_"chr"$', "chroma", "$abs(C_y - C_x) slash C_x$"),
             ("change", "$cal(L)_Delta$", "change", "$norm(y - x)_1$"), ("range", '$cal(L)_"rng"$', "range", "$max(0, |y| - 1)$")]
    for i, (k, name, title, f) in enumerate(cards):
        with c.group(a("cond") * (0.25 + 0.75 * p("l_" + k))):
            loss_card(c, 640 + i * 236, R3 - 62, 222, 122, title, name, f, f"weight {ST['weight'][k]:g}",
                      value=f"{ST['loss'][k]:.3f}" if p("l_" + k) >= 1 else None)

    # round trip
    for k, r, img, n in (("noisy1", R4, "step/noisy1", 1), ("noisy2", R2, "step/noisy2", 2)):
        connector(f"y_n{n}")
        with c.group(a(k)):
            c.text("clip, add noise", CY - 36, (r + R3) / 2 + 7, SMALL, color=INK2, anchor="r")
        picture(k, im[img], CY, r, GEN, "$tilde(y)$" if n == 1 else "$tilde(y)'$", (-72, -34, "r"))
    connector("n1_g")
    gen("g_b", CG2, R4, 0, "red")
    connector("g_back")
    picture("back", im["step/back"], CO, R4, GEN, "$hat(x)$", (-72, -34, "r"))
    with c.group(a("l_cyc") * (0.25 + 0.75 * p("l_cyc"))):
        tag(c, CO, R4 + 82, '$cal(L)_"cyc" = norm(hat(x) - x)_1$', ST["loss"]["cycle"], p("l_cyc") >= 1)

    # path
    connector("n2_g")
    gen("g_2", CG2, R2, B, "$b$")
    connector("g_two")
    picture("two", im["step/two"], CO, R2, GEN)
    connector("x_gd", INK2, "9 6")
    gen("g_d", CG2, R1, B, "$b$", frozen=True)
    connector("g_dir", INK2, "9 6")
    picture("direct", im["step/direct"], CO, R1, INK2)
    connector("dir_l", LOSS, tip=False)
    connector("two_l", LOSS)
    with c.group(a("l_path") * (0.25 + 0.75 * p("l_path"))):
        loss_card(c, 1186, (R1 + R2) / 2 - 62, 380, 124, "path", '$cal(L)_"path"$',
                  '$norm(G(tilde(y)\', b) - "sg"[G(x, b)])_1$', "weight 1",
                  value=f"{ST['loss']['path']:.3f}" if p("l_path") >= 1 else None)
    with c.group(a("g_d")):  # stop-gradient bars
        for d in (-6, 6):
            c.line(CG2 + 92 + d, R1 - 17, CG2 + 92 + d, R1 + 17, GRAD, 4)

    # identity
    connector("x_gi")
    gen("g_i", CG2, R5, 0, "red")
    connector("g_id")
    picture("ident", im["step/identity"], CO, R5, GEN, '$y_"id"$', (-72, -30, "r"))
    with c.group(a("l_id") * (0.25 + 0.75 * p("l_id"))):
        tag(c, CO, R5 + 82, '$cal(L)_"id" = norm(y_"id" - x)_1$', ST["loss"]["identity"], p("l_id") >= 1)

    # discriminator
    connector("back_d")
    connector("id_d")
    connector("real_d")
    with c.group(a("reals")):
        for d in (16, 8):
            x0, y0 = CO - I / 2 + d, R6 + I / 2 + d
            c.path(f"M{x0} {y0 - 6}V{y0}H{x0 + I}V{y0 - I}H{x0 + I - 6}", stroke=INK, sw=2, cap="butt")
    picture("reals", im["reds"][11], CO, R6)
    with c.group(a("reals")):
        c.text("other real", CO - 76, R6 - 4, SMALL, color=INK2, anchor="r")
        c.text("red images $x'$", CO - 76, R6 + 24, SMALL, color=INK2, anchor="r")
    with c.group(a("disc")):
        on = "disc" in active
        c.rect(CD - 40, R4 - 50, 80, R6 - R4 + 108, 12, fill=mix(DISC_FILL, DISC, 0.18) if on else DISC_FILL, stroke=DISC,
               sw=3 if on else 2.5)
        c.text("$D$", CD, (R4 + R6) / 2 + 14, 40, color=DISC, anchor="c")
    connector("d_adv", LOSS)
    connector("d_d", DISC)
    with c.group(a("l_adv") * (0.25 + 0.75 * p("l_adv"))):
        loss_card(c, 1330, R4 - 26, 236, 152, "trains $G$", '$cal(L)_"adv"$', '$log(1 + e^(-D(hat(x))))$', "weight 0.1",
                  value=f"{ST['loss']['adv']:.2f}" if p("l_adv") >= 1 else None)
        c.text('same for $y_"id"$', 1346, R4 + 74, SMALL - 1, color=INK2)
    with c.group(a("l_d") * (0.25 + 0.75 * p("l_d"))):
        loss_card(c, 1330, R6 - 100, 236, 118, "trains $D$", "$cal(L)_D$", "real or generated?", None,
                  note="generated: detached", color=DISC, fill=DISC_FILL)
    with c.group(a("disc")):
        c.text("$D$ sees red objects only, so", 1330, R4 + 158, SMALL, 600, DISC)
        c.text("colour plays no part in", 1330, R4 + 185, SMALL, 600, DISC)
        c.text("telling real from generated", 1330, R4 + 212, SMALL, 600, DISC)

    # gradients
    if grad > 0:
        for k, f in GRADS:
            pts = NET[k]
            x, y = along(pts, f)
            x2, y2 = along(pts, f + 0.02)
            d = math.dist((x, y), (x2, y2))
            ux, uy = (x - x2) / d, (y - y2) / d  # against the arrow
            side = -1 if k in ("y_n1", "y_n2") else 1
            ox, oy = (side * 17, 0) if abs(uy) > 0.5 else (0, 17)
            with c.group(grad * a(k)):
                c.arrow([(x + ox - ux * 13, y + oy - uy * 13), (x + ox + ux * 13, y + oy + uy * 13)], GRAD, 3, 13)

    # legend
    lx, ly = 42, 1010
    c.line(lx, ly - 30, 560, ly - 30, HAIR, 2)
    c.arrow([(lx, ly), (lx + 52, ly)], INK, 3, 14)
    c.text("forward pass", lx + 66, ly + 7, SMALL)
    c.arrow([(lx, ly + 38), (lx + 52, ly + 38)], LOSS, 3, 14)
    c.text("to a loss", lx + 66, ly + 45, SMALL)
    c.arrow([(lx + 40, ly + 76), (lx + 12, ly + 76)], GRAD, 3, 13)
    c.text("gradient to $G$", lx + 66, ly + 83, SMALL)
    c.arrow([(lx + 270, ly), (lx + 322, ly)], INK2, 3, 14, "9 6")
    for d in (-6, 6):
        c.line(lx + 292 + d, ly + 24, lx + 292 + d, ly + 52, GRAD, 4)
    c.text("no gradient", lx + 336, ly + 7, SMALL)
    c.text('stop-gradient (sg)', lx + 336, ly + 45, SMALL)
    c.generator(lx + 296, ly + 78, 44, 30, label="$G$", size=15)
    c.text("one network, shared weights", lx + 336, ly + 85, SMALL)
    c.text(f"Images and loss values: test image, selected model (iteration {ST['iter']}).", lx, ly + 130, SMALL - 1,
           color=INK2)


def tag(c, x, y, markup, value, shown):
    """Loss chip under an image, centred at x."""
    w = text_width(markup, SMALL)
    full = w + text_width(f"{value:.3f}", SMALL, 600) + 42
    x0 = x - full / 2
    c.rect(x0, y - 17, full, 36, 8, fill=LOSS_FILL, stroke=LOSS, sw=1.8)
    c.text(markup, x0 + 14, y + 8, SMALL)
    if shown:
        c.text(f"{value:.3f}", x0 + full - 14, y + 8, SMALL, 600, LOSS, "r")


if __name__ == "__main__":
    c = Canvas(W, H)
    diagram(c)
    c.save("overview", 2400)
