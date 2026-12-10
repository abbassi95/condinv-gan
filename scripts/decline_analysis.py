"""Error against the real target, by region, for every snapshot (ckpt_<iter>.pt) of the given runs.

Regions: interior (object mask eroded by 1 px, where the hue loss is computed), border (object mask
minus interior), outer band (changed pixels outside the object mask). For each region: MAE against the
real target in grey levels, and the fraction of coloured pixels whose hue is nearer to the source hue
(red) than to the requested hue. Also the mean-hue loss on the whole object mask (val_cond_loss), which
needs no target image.

Usage: python scripts/decline_analysis.py runs/v2_pixel_s1 runs/l2_loop_s1 ...
"""

import re
import sys
from pathlib import Path

import numpy as np
import torch

from condinv.conditions import condition_loss, erode, hue_chroma_vector, measure_hue
from condinv.data import N_HUES, hue_vector
from condinv.models import Generator
from condinv.train import GPUData

device = torch.device("cuda")
val = GPUData("val", device, n=1024)
vh = np.random.default_rng(123).integers(1, N_HUES, len(val))
hues = torch.from_numpy(vh).to(device)
targets = torch.from_numpy(val.ds.image(val.tids, vh)).to(device).permute(0, 3, 1, 2).float() / 127.5 - 1
table = torch.from_numpy(hue_vector(np.arange(N_HUES))).to(device)
x = val.images(torch.arange(len(val), device=device))
interior = erode(val.core)
regions = {"interior": interior, "border": val.core & ~interior, "outer": val.changed & ~val.core}


def stats(out):
    err = (out - targets).abs().mean(1) * 127.5
    v = hue_chroma_vector(out)
    chroma = v.norm(dim=1)
    unit = v / (chroma[:, None] + 1e-6)
    to_src = (unit * table[0][None, :, None, None]).sum(1)
    to_tgt = (unit * table[hues][:, :, None, None]).sum(1)
    src_like = (to_src > to_tgt) & (chroma > 0.1)
    row = {}
    for name, m in regions.items():
        row[f"{name}_mae"] = ((err * m).sum() / m.sum()).item()
        row[f"{name}_src"] = ((src_like & m).sum() / (m & (chroma > 0.1)).sum().clamp_min(1)).item()
    row["cond_full"] = condition_loss(measure_hue(out, val.core), table[hues]).mean().item()
    return row


for run in map(Path, sys.argv[1:]):
    cks = sorted(run.glob("ckpt_*.pt"), key=lambda p: int(re.findall(r"\d+", p.name)[0]))
    print(f"\n{run.name}")
    cols = None
    for ck in cks:
        G = Generator().to(device).eval()
        G.load_state_dict(torch.load(ck, map_location=device)["G_ema"])
        with torch.no_grad():
            out = torch.cat([G(x[i:i + 256], table[hues[i:i + 256]]) for i in range(0, len(x), 256)]).clamp(-1, 1)
        row = stats(out)
        if cols is None:
            cols = list(row)
            print(f"{'iter':>6s} " + " ".join(f"{c:>13s}" for c in cols))
        print(f"{ck.stem[5:]:>6s} " + " ".join(f"{row[c]:13.4f}" for c in cols))
