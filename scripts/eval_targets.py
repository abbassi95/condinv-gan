"""Target and loop metrics (validate_targets) for the EMA generator of one or more runs.

Usage: python scripts/eval_targets.py runs/v2_pixel_s0 [runs/other ...]
Uses best.pt, else final.pt, else last.pt. Same val images and target hues as training.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from condinv.data import N_HUES, hue_vector
from condinv.models import Generator
from condinv.train import GPUData, validate_targets

device = torch.device("cuda")
val = GPUData("val", device, n=1024)
vh = np.random.default_rng(123).integers(1, N_HUES, len(val))
targets = torch.from_numpy(val.ds.image(val.tids, vh)).to(device).permute(0, 3, 1, 2).contiguous()
hue_table = torch.from_numpy(hue_vector(np.arange(N_HUES))).to(device)
for run in sys.argv[1:]:
    run = Path(run)
    ck = next(run / f for f in ("best.pt", "final.pt", "last.pt") if (run / f).exists())
    G = Generator().to(device)
    G.load_state_dict(torch.load(ck, map_location=device)["G_ema"])
    m = validate_targets(G, val, targets, torch.from_numpy(vh).to(device), hue_table)
    print(run.name, ck.name, json.dumps({k: round(v, 4) for k, v in m.items()}))
