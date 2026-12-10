"""Generator outputs for a few val sources at all 9 target hues. Usage: python scripts/show_run.py runs/<name> [...]

The last row of each block shows the real paired targets, for visual inspection only.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from condinv.data import N_HUES, ShapesData, hue_vector, to_float
from condinv.models import Generator

ds = ShapesData("val")
tids = ds.tids[[3, 250, 1000]]
src = torch.from_numpy(to_float(ds.source(tids))).permute(0, 3, 1, 2).cuda()
table = torch.from_numpy(hue_vector(np.arange(N_HUES))).cuda()


def u8(x):
    return ((x.clamp(-1, 1).permute(0, 2, 3, 1) + 1) * 127.5).round().byte().cpu().numpy()


for run in map(Path, sys.argv[1:]):
    ck_file = run / "final.pt" if (run / "final.pt").exists() else run / "last.pt"  # stopped runs
    ck = torch.load(ck_file, map_location="cuda")
    G = Generator().cuda().eval()
    G.load_state_dict(ck["G_ema"])
    fig, ax = plt.subplots(2 * len(tids), N_HUES, figsize=(N_HUES * 1.1, 2.3 * len(tids)))
    with torch.no_grad():
        for i in range(len(tids)):
            outs = u8(G(src[i:i + 1].expand(N_HUES, -1, -1, -1), table))
            for h in range(N_HUES):
                ax[2 * i, h].imshow(outs[h])
                ax[2 * i + 1, h].imshow(ds.image(tids[i], h))
            ax[2 * i, 0].set_ylabel(f"G, t{tids[i]}", fontsize=7)
            ax[2 * i + 1, 0].set_ylabel("real", fontsize=7)
    for a in ax.ravel():
        a.set_xticks([])
        a.set_yticks([])
    for h in range(N_HUES):
        ax[0, h].set_title(f"hue {h}" + (" (id)" if h == 0 else ""), fontsize=7)
    fig.suptitle(f"{run.name} ({ck_file.name}): generator outputs (EMA) and real paired images", fontsize=9)
    fig.tight_layout()
    fig.savefig(run / "samples.png", dpi=100)
    plt.close(fig)
    print(run / "samples.png")
