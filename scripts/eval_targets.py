"""Target and loop metrics (validate_targets) for the EMA generator of one or more runs.

Usage: python scripts/eval_targets.py [--split=test] [--out=file.json] runs/v2_pixel_s0 [runs/other ...]
Uses best.pt, else final.pt, else last.pt. The default split is val: the same 1024 val images and
target hues as during training. With --split=test all test tuples are used, each with one random
target hue (seed 123). --out writes one record per run (run, checkpoint, iteration, metrics) as JSON.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from condinv.data import N_HUES, hue_vector
from condinv.models import Generator
from condinv.train import GPUData, validate_targets

opts = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--"))
runs = [a for a in sys.argv[1:] if not a.startswith("--")]
split = opts.get("split", "val")
device = torch.device("cuda")
data = GPUData(split, device, n=1024 if split == "val" else None)
vh = np.random.default_rng(123).integers(1, N_HUES, len(data))
targets = torch.from_numpy(data.ds.image(data.tids, vh)).to(device).permute(0, 3, 1, 2).contiguous()
hue_table = torch.from_numpy(hue_vector(np.arange(N_HUES))).to(device)
records = []
for run in map(Path, runs):
    ck = next(run / f for f in ("best.pt", "final.pt", "last.pt") if (run / f).exists())
    state = torch.load(ck, map_location=device, weights_only=False)
    G = Generator().to(device)
    G.load_state_dict(state["G_ema"])
    with torch.no_grad():
        m = validate_targets(G, data, targets, torch.from_numpy(vh).to(device), hue_table)
    rec = {"run": run.name, "checkpoint": ck.name, "iter": state.get("iter"), "split": split,
           **{k: round(v, 4) for k, v in m.items()}}
    records.append(rec)
    print(json.dumps(rec), flush=True)
if "out" in opts:
    Path(opts["out"]).write_text(json.dumps(records, indent=1))
