"""How strongly each generator loss term pushes, at a saved checkpoint.

For each weighted term it reports, averaged over a few training batches:
  out_obj / out_rest: norm of the gradient on the first output y = G(x, c), inside the changed region
                      (object and its border) and outside it
  param:              norm of the gradient on the generator weights
and the cosine between the weight gradients of every pair of terms (negative: the terms pull the weights
in opposite directions).

Usage: python scripts/grad_balance.py runs/l2_loop_s0 [runs/v2_pixel_s0_metrics ...]
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from condinv.conditions import chroma_loss, erode, mean_chroma, pixel_hue_loss
from condinv.data import N_HUES, hue_vector
from condinv.discriminator import Discriminator
from condinv.models import Generator
from condinv.train import Config, GPUData, noisy_channel, sample_hues

device = torch.device("cuda")
data = GPUData("train", device)
hue_table = torch.from_numpy(hue_vector(np.arange(N_HUES))).to(device)
N_BATCH = 8


def terms(G, D, x, core, hue_idx, cfg, gen):
    """Weighted loss terms, as in train.generator_losses, kept separate. Returns (dict, first output)."""
    c = hue_table[hue_idx]
    out = G(x, c)
    ident, tgt = hue_idx == 0, hue_idx != 0
    change = (out - x).abs().mean((1, 2, 3))
    seen = out.clamp(-1, 1)
    t = {
        "colour meter": cfg.alpha * pixel_hue_loss(seen, erode(core), c)[tgt].mean(),
        "colour strength": cfg.chroma_weight * chroma_loss(mean_chroma(seen, core), mean_chroma(x, core))[tgt].mean(),
        "identity": cfg.beta * change[ident].mean(),
        "minimal change": cfg.gamma * change[tgt].mean(),
        "valid range": cfg.range_weight * torch.relu(out.abs() - 1).mean(),
    }
    adv_in = out
    if cfg.variant == "loop":
        red = hue_table[torch.zeros_like(hue_idx)]
        back = G(noisy_channel(out, cfg.loop_noise, gen), red)
        cb = hue_table[torch.randint(1, N_HUES, hue_idx.shape, generator=gen, device=device)]
        with torch.no_grad():
            direct = G(x, cb)
        two = G(noisy_channel(out, cfg.loop_noise, gen), cb)
        t["round trip"] = cfg.cyc_weight * (back - x).abs().mean((1, 2, 3))[tgt].mean()
        t["route check"] = cfg.path_weight * (two - direct).abs().mean((1, 2, 3))[tgt].mean()
        adv_in = torch.where(ident[:, None, None, None], out, back)
    if D is not None and cfg.adv_weight > 0:
        t["discriminator"] = cfg.adv_weight * F.softplus(-D(adv_in.clamp(-1, 1))[0]).mean()
    return t, out


for run in map(Path, sys.argv[1:]):
    ck_path = run / "final.pt" if (run / "final.pt").exists() else run / "last.pt"
    ck = torch.load(ck_path, map_location=device)
    cfg = Config(**{k: v for k, v in json.load(open(run / "config.json")).items() if k != "betas"})
    G = Generator().to(device)
    G.load_state_dict(ck["G"])  # the trained weights, not the EMA copy
    D = None
    if "D" in ck:
        D = Discriminator(cond_head_sn=cfg.cond_head_sn).to(device).eval().requires_grad_(False)
        D.load_state_dict(ck["D"])
    params = [p for p in G.parameters() if p.requires_grad]
    gen = torch.Generator(device=device).manual_seed(7)
    stats, gvecs = {}, {}
    for _ in range(N_BATCH):
        idx = torch.randint(0, len(data), (cfg.batch,), generator=gen, device=device)
        x, core, changed = data.images(idx), data.core[idx], data.changed[idx]
        hue_idx = sample_hues(cfg.batch, cfg.pi_id, gen, device)
        t, out = terms(G, D, x, core, hue_idx, cfg, gen)
        m = changed[:, None].expand_as(out)
        for name, val in t.items():
            g = torch.autograd.grad(val, [out] + params, retain_graph=True, allow_unused=True)
            go = g[0] if g[0] is not None else torch.zeros_like(out)
            gp = torch.cat([(p if p is not None else torch.zeros_like(q)).flatten() for p, q in zip(g[1:], params)])
            s = stats.setdefault(name, np.zeros(4))
            s += [val.item(), go[m].norm().item(), go[~m].norm().item(), gp.norm().item()]
            gvecs[name] = gvecs.get(name, 0) + gp
    print(f"\n{run.name} ({ck_path.name}), mean over {N_BATCH} batches of {cfg.batch}")
    print(f"{'term':16s} {'value':>8s} {'out_obj':>9s} {'out_rest':>9s} {'param':>9s}")
    for name, s in stats.items():
        s = s / N_BATCH
        print(f"{name:16s} {s[0]:8.4f} {s[1]:9.2e} {s[2]:9.2e} {s[3]:9.2e}")
    names = list(gvecs)
    print("cosine between weight gradients (summed over batches):")
    print(" " * 16 + "".join(f"{n[:9]:>10s}" for n in names))
    for a in names:
        row = [F.cosine_similarity(gvecs[a], gvecs[b], dim=0).item() for b in names]
        print(f"{a:16s}" + "".join(f"{v:10.2f}" for v in row))
