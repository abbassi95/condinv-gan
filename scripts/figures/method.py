"""docs/assets/method.gif: the diagram of architecture.py, computed one step after the other.

All images and loss values belong to one test image and the selected model.
"""

from architecture import *

TOP = 96
# title, sentences, length in seconds, {element: (start, duration)}, further elements in focus
STEPS = [
    ("Generate", ["$G$ gets a real red image $x$ and a requested hue $c$, here blue."], 3.6,
     {"x": (0.2, .5), "x_g1": (.8, .4), "g1": (.8, .1), "g1_y": (1.3, .4), "y": (1.7, .6)}, []),
    ("Enforce the condition", ["Fixed functions measure $y$: right hue, same colour strength, few other changes, valid range."], 4.2,
     {"y_l": (.2, .4), "cond": (.2, .1), "l_hue": (.7, .3), "l_chroma": (1.0, .3), "l_change": (1.3, .3), "l_range": (1.6, .3)},
     ["y"]),
    ("Round trip", ["$y$ is mapped back to red and must return $x$.", "The noise stops $G$ from hiding the red object in $y$."], 5.0,
     {"h_back": (0, .1), "y_n1": (.2, .4), "noisy1": (.6, .5), "n1_g": (1.2, .4), "g_b": (1.2, .1), "g_back": (1.7, .4),
      "back": (2.1, .6), "l_cyc": (2.8, .3)}, ["y", "x"]),
    ("Identity", ["For a quarter of the batch the request is red itself, and the image must stay as it is."], 3.6,
     {"h_id": (0, .1), "x_gi": (.2, .7), "g_i": (.6, .1), "g_id": (1.0, .4), "ident": (1.4, .5), "l_id": (2.0, .3)}, ["x"]),
    ("Discriminator", ["$D$ compares red objects with red objects, so colour plays no part in what it learns.",
                       "Its gradient reaches $y$ only through the round trip."], 6.6,
     {"reals": (.2, .5), "back_d": (.7, .4), "id_d": (.7, .4), "real_d": (.7, .4), "disc": (.7, .1), "d_d": (1.4, .4),
      "l_d": (1.7, .3), "d_adv": (1.4, .4), "l_adv": (1.7, .3)},
     ["back", "ident", "g_back", "g_b", "n1_g", "noisy1", "y_n1", "y", "g1_y", "g1"]),
    ("Path consistency", ["Going to green over blue must give the same image as going there directly.",
                          "The direct image is the reference and gets no gradient."], 5.4,
     {"h_path": (0, .1), "x_gd": (.2, .7), "g_d": (.6, .1), "g_dir": (.9, .4), "direct": (1.3, .5), "y_n2": (.4, .4),
      "noisy2": (.8, .5), "n2_g": (1.4, .4), "g_2": (1.4, .1), "g_two": (1.9, .4), "two": (2.3, .5), "dir_l": (2.9, .4),
      "two_l": (2.9, .4), "l_path": (3.3, .3)}, ["y", "x"]),
    ("Update $G$", ["The weighted sum of all losses updates the one shared network $G$. Then the next batch follows."], 5.6, {}, None),
]
START = np.cumsum([0] + [s[2] for s in STEPS])
WHEN = {k: (i, START[i] + a, d) for i, s in enumerate(STEPS) for k, (a, d) in s[3].items()}
ADV = ["d_adv", "back_d", "g_back", "n1_g", "y_n1", "g1_y"]
ROUTES = [ADV, ["d_adv", "id_d", "g_id"], ["y_l", "g1_y"], ["two_l", "g_two", "n2_g", "y_n2", "g1_y"]]


def draw(t):
    i = int(np.searchsorted(START, t, "right") - 1)
    u = t - START[i]

    def level(k, j):
        """Opacity of element k while step j is active."""
        own = WHEN[k][0] if k in WHEN else 0
        focus = STEPS[j][4]
        if focus is None or own == j or k in focus:
            return 1.0
        return 0.36 if own < j else 0.13

    def a(k):
        if k in ("l_cyc", "l_id") or k in WHEN:
            f = ramp(u, 0, 0.4)
            return level(k, i) if i == 0 else level(k, i - 1) * (1 - f) + level(k, i) * f
        return 1.0

    def p(k):
        return ramp(t, *WHEN[k][1:]) if k in WHEN else 1.0

    now = {k for k, (j, s, d) in WHEN.items() if j == i and s <= t < s + 0.9 and k[0] in "gd"}
    c = Canvas(W, H + TOP)
    title, lines, *_ = STEPS[i]
    c.circle(CX - 34, 54, 23, INK)
    c.text(str(i + 1), CX - 34, 64, 29, 600, BG, "c")
    c.text(title, CX + 6, 66, TITLE, 600)
    for j, s in enumerate(lines):
        c.text(s, CX - 56, 116 + 34 * j, BODY + 1, color=INK2)
    # progress
    for j in range(len(STEPS)):
        x = W - 40 - (len(STEPS) - j) * 58
        c.rect(x, 50, 48, 7, 3.5, fill=HAIR)
        f = 1 if j < i else (u / STEPS[j][2] if j == i else 0)
        if f > 0.02:
            c.rect(x, 50, 48 * f, 7, 3.5, fill=INK2)
    with c.group(transform=f"translate(0 {TOP})"):
        last = i == len(STEPS) - 1
        diagram(c, p, a, now, grad=ramp(u, 3.2, .5) if last else 0)
        # gradients travelling against the arrows
        runs = [(ADV, 3.2, 2.6)] if STEPS[i][0] == "Discriminator" else [(r, .4, 2.6) for r in ROUTES] if last else []
        for route, s, d in runs:
            if s <= u < s + d:
                segs = [NET[k][::-1] for k in route]
                left = (u - s) / d * sum(map(length, segs))
                for g in segs:
                    if left <= length(g):
                        f = left / length(g)
                        (x, y), (x2, y2) = along(g, f), along(g, min(f + .04, 1))
                        if f > .95:
                            (x, y), (x2, y2) = along(g, .9), along(g, .95)
                        n = math.dist((x, y), (x2, y2)) or 1
                        ux, uy = (x2 - x) / n, (y2 - y) / n
                        c.circle(x, y, 19, BG, GRAD, 3)
                        c.arrow([(x - 11 * ux, y - 11 * uy), (x + 12 * ux, y + 12 * uy)], GRAD, 4, 15)
                        break
                    left -= length(g)
    return c


if __name__ == "__main__":
    # start on the finished diagram, so that the first frame is complete
    T = START[-1]
    animate("method", lambda t: draw((t + T - 1.0) % T), T, W, gif_width=1280, fps=10,
            scenes=[0] + [1.0 + s for s in START[:-1]])
