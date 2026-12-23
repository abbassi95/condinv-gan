"""Collect every image and number used by the figures into outputs/figure_data.npz and .json.

Usage: python scripts/figures/collect.py

Needs the prepared data set, the runs/ folder and a GPU (about three minutes). The two output files are
part of the repository, so the figures themselves can be rebuilt without any of these. Images are
stored as the uint8 network outputs, 64 x 64 pixels, without any processing.
"""

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from condinv.conditions import chroma_loss, erode, evaluate_hue, mean_chroma, pixel_hue_loss
from condinv.data import N_HUES, ShapesData, factor_indices, hue_vector, image_index, to_float
from condinv.discriminator import Discriminator
from condinv.models import Generator
from condinv.simulator import simulate
from condinv.train import Config, noisy_channel

OUT = Path("outputs")
BASE = [f"runs/sel_base_s{s}" for s in range(3)]
L2 = [f"runs/sel_l2_s{s}" for s in range(3)]
LONG = {"baseline": ["v2_pixel_s0_metrics", "v2_pixel_s1", "v2_pixel_s2"],
        "proposed": ["l2_loop_s0", "l2_loop_s1", "l2_loop_s2"]}
dev = torch.device("cuda")
table = torch.from_numpy(hue_vector(np.arange(N_HUES))).to(dev)
ds = ShapesData("test")
img, num = {}, {}


def load(path):
    path = Path(path)
    if path.is_dir():
        path = next(path / f for f in ("best.pt", "final.pt", "last.pt") if (path / f).exists())
    G = Generator().to(dev).eval()
    state = torch.load(path, map_location=dev, weights_only=False)
    G.load_state_dict(state["G_ema"])
    return G, state


def t(u8):
    return torch.from_numpy(to_float(u8)).permute(0, 3, 1, 2).to(dev)


def u8(x):
    return ((x.clamp(-1, 1).permute(0, 2, 3, 1) + 1) * 127.5).round().byte().cpu().numpy()


@torch.no_grad()
def run(G, src, hues):
    return u8(G(t(src), table[torch.as_tensor(np.asarray(hues), device=dev)]))


def object_mae(a, b, mask):
    """Mean absolute difference in grey levels over the mask, per image."""
    e = np.abs(a.astype(np.float32) - b.astype(np.float32)).mean(-1)
    return (e * mask).sum((1, 2)) / mask.sum((1, 2))


def example(name, tid, hue, base, prop):
    """Stores input, both outputs, the real target and the object masks of one test request."""
    tid, hue = np.atleast_1d(tid), np.atleast_1d(hue)
    src, real, core = ds.source(tid), ds.image(tid, hue), ds.mask_core(tid)
    b, p = run(base, src, hue), run(prop, src, hue)
    img.update({f"{name}/source": src, f"{name}/real": real, f"{name}/baseline": b,
                f"{name}/proposed": p, f"{name}/core": core, f"{name}/changed": ds.mask_changed(tid)})
    num[name] = {"tid": tid.tolist(), "hue": hue.tolist(),
                 "mae_baseline": object_mae(b, real, core).tolist(),
                 "mae_proposed": object_mae(p, real, core).tolist()}


# ---- error of the six selected checkpoints on every test tuple at all nine target hues ----
n = len(ds.tids)
core, ecore = [], []
sources = ds.source(ds.tids)
core = ds.mask_core(ds.tids)
ct = torch.from_numpy(core).to(dev)
src_t = torch.from_numpy(sources).to(dev).permute(0, 3, 1, 2)
real_t = [torch.from_numpy(ds.image(ds.tids, np.full(n, h))).to(dev).permute(0, 3, 1, 2) for h in range(1, N_HUES)]


def to_u8_t(x):
    return ((x.clamp(-1, 1) + 1) * 127.5).round()


@torch.no_grad()
def errors_all_hues(fn):
    out = np.zeros((n, 9), np.float32)
    for h in range(1, N_HUES):
        for s in range(0, n, 400):
            y = to_u8_t(fn(src_t[s:s + 400].float() / 127.5 - 1, h, slice(s, s + 400)))
            e = (y - real_t[h - 1][s:s + 400].float()).abs().mean(1)
            m = ct[s:s + 400]
            out[s:s + 400, h - 1] = ((e * m).sum((1, 2)) / m.sum((1, 2))).cpu().numpy()
    return out


nets = {"baseline": [load(p)[0] for p in BASE], "proposed": [load(p)[0] for p in L2]}
err = {k: np.stack([errors_all_hues(lambda x, h, _, G=G: G(x, table[torch.full((len(x),), h, device=dev)]))
                    for G in v]) for k, v in nets.items()}
changed = torch.from_numpy(ds.mask_changed(ds.tids))
err["hsv"] = errors_all_hues(lambda x, h, sl: simulate(x.cpu(), changed[sl], torch.full((len(x),), h / N_HUES),
                                                       "hsv").to(dev))[None]
num["per_hue_object_mae"] = {k: v.mean(1).tolist() for k, v in err.items()}

# hue accuracy with the request of the test protocol (one random hue per tuple, seed 123)
vh = np.random.default_rng(123).integers(1, N_HUES, n)
num["hue_accuracy"] = {}
for k, v in nets.items():
    acc = []
    for G in v:
        y = np.concatenate([run(G, sources[s:s + 400], vh[s:s + 400]) for s in range(0, n, 400)])
        acc.append(float((evaluate_hue(y, core)[1] == vh).mean()))
    num["hue_accuracy"][k] = acc

# ---- examples ----
B0, P0 = nets["baseline"][0], nets["proposed"][0]
e0 = err["proposed"][0][np.arange(n), vh - 1]
order = np.argsort(e0)
pct = [10, 50, 90, 99]
rank = [order[int(round(p / 100 * (n - 1)))] for p in pct]
example("percentiles", ds.tids[rank], vh[rank], B0, P0)
num["percentiles"]["percentile"] = pct
num["percentiles"]["test_quartiles"] = np.percentile(e0, [25, 50, 75]).tolist()

# demo: two shapes, three hues each. Tuples are drawn with a fixed seed among large objects whose
# errors at the three hues are all between the 25th and 75th percentile of the test split at that hue.
fac = factor_indices(image_index(ds.tids, np.zeros(n, int)))
rng = np.random.default_rng(0)
q1, q3 = np.percentile(err["proposed"][0], [25, 75], axis=0)
demo_t, demo_h = [], []
for shape, hues in ((2, (7, 4, 1)), (0, (5, 9, 2))):  # sphere, cube
    ok = (fac[:, 4] == shape) & (fac[:, 3] >= 5) & ~np.isin(fac[:, 1], (0, 1, 9)) & ~np.isin(fac[:, 0], (0, 1, 9))
    for h in hues:
        e = err["proposed"][0][:, h - 1]
        ok &= (e >= q1[h - 1]) & (e <= q3[h - 1])
    pick = rng.choice(np.flatnonzero(ok))
    num.setdefault("demo_candidates", []).append(int(ok.sum()))
    demo_t += [ds.tids[pick]] * 3
    demo_h += list(hues)
example("demo", demo_t, demo_h, B0, P0)
reds = ds.tids[np.random.default_rng(3).choice(n, 12, replace=False)]
img["reds"] = ds.source(reds)

# sweep: a capsule and a cube at every hue
sweep_t = [ds.tids[410], ds.tids[1500]]
example("sweep", np.repeat(sweep_t, 9), np.tile(np.arange(1, 10), 2), B0, P0)

# failures
f_t = ds.tids[[410, 1500, 7]]
for key, path, hue in (("nonoise", "runs/l3_nonoise_s0", 5), ("long", "runs/v2_pixel_s1/ckpt_20000.pt", 7),
                       ("fullmask", "runs/b_fullmask_s1/ckpt_4000.pt", 7)):
    G = load(path)[0]
    src, h = ds.source(f_t), np.full(3, hue)
    out, real = run(G, src, h), ds.image(f_t, h)
    img.update({f"fail_{key}/source": src, f"fail_{key}/out": out, f"fail_{key}/real": real})
    num[f"fail_{key}"] = {"hue": hue, "path": path, "mae": object_mae(out, real, ds.mask_core(f_t)).tolist()}
worst = order[-1 - np.arange(0, 48)][::16]  # ranks 1, 17 and 33 of 4800
example("fail_worst", ds.tids[worst], vh[worst], B0, P0)

# ---- one training step, worked out for one image with the selected proposed model ----
cfg = Config(**{k: v for k, v in json.load(open(f"{L2[0]}/config.json")).items() if k in Config.__dataclass_fields__})
G, state = load(L2[0])
D = Discriminator(cond_head_sn=cfg.cond_head_sn).to(dev).eval()
D.load_state_dict(state["D"])
C, B, TID = 7, 4, ds.tids[410]
gen = torch.Generator(device=dev).manual_seed(0)
with torch.no_grad():
    x, core1 = t(ds.source([TID])), torch.from_numpy(ds.mask_core([TID])).to(dev)
    c, b, red = table[[C]], table[[B]], table[[0]]
    y = G(x, c)
    n1, n2 = noisy_channel(y, cfg.loop_noise, gen), noisy_channel(y, cfg.loop_noise, gen)
    back, two, direct, ident = G(n1, red), G(n2, b), G(x, b), G(x, red)
    seen = y.clamp(-1, 1)
    l1 = lambda p, q: (p - q).abs().mean().item()
    num["step"] = {
        "tid": int(TID), "hue": C, "second_hue": B, "iter": state["iter"],
        "loss": {"hue": pixel_hue_loss(seen, erode(core1), c).item(),
                 "chroma": chroma_loss(mean_chroma(seen, core1), mean_chroma(x, core1)).item(),
                 "change": l1(y, x), "range": torch.relu(y.abs() - 1).mean().item(), "cycle": l1(back, x),
                 "path": l1(two, direct), "identity": l1(ident, x),
                 "adv": F.softplus(-D(back.clamp(-1, 1))[0]).mean().item(),
                 "adv_identity": F.softplus(-D(ident.clamp(-1, 1))[0]).mean().item()},
        "weight": {"hue": cfg.alpha, "chroma": cfg.chroma_weight, "change": cfg.gamma, "range": cfg.range_weight,
                   "cycle": cfg.cyc_weight, "path": cfg.path_weight, "identity": cfg.beta, "adv": cfg.adv_weight}}
    for k, v in dict(x=x, y=y, noisy1=n1, noisy2=n2, back=back, two=two, direct=direct, identity=ident).items():
        img[f"step/{k}"] = u8(v)[0]

# ---- training of the proposed model, seed 0, one snapshot per epoch ----
tr_t, tr_h = [ds.tids[410], ds.tids[1500]], [1, 4, 5, 7, 9]
tt, hh = np.repeat(tr_t, len(tr_h)), np.tile(tr_h, len(tr_t))
its = list(range(600, 12001, 600))
img["training/out"] = np.stack([run(load(f"{L2[0]}/ckpt_{i}.pt")[0], ds.source(tt), hh) for i in its])
img["training/real"], img["training/source"] = ds.image(tt, hh), ds.source(tt)
num["training"] = {"iters": its, "hues": tr_h, "selected": state["iter"]}

# ---- logs ----
keep = ("iter", "val_cond_loss", "val_tgt_obj_mae", "val_tgt_edge_mae", "val_shading_corr", "val_hue_acc")
read = lambda r: [{k: rec[k] for k in keep if k in rec} for rec in map(json.loads, open(f"runs/{r}/log.jsonl"))]
num["log_long"] = {k: {r: read(r) for r in v} for k, v in LONG.items()}
num["log_selected"] = read("sel_l2_s0")
num["log_ablation"] = {r: read(r) for r in ("l1_cycle_s0", "l3_nonoise_s0")}

np.savez_compressed(OUT / "figure_data.npz", **{k: np.asarray(v) for k, v in img.items()})
(OUT / "figure_data.json").write_text(json.dumps(num, indent=1) + "\n")
print(f"{(OUT / 'figure_data.npz').stat().st_size / 1e6:.2f} MB, {len(img)} arrays")
for k in ("percentiles", "demo", "demo_candidates", "hue_accuracy", "per_hue_object_mae", "step", "fail_worst"):
    print(k, json.dumps(num[k]))
