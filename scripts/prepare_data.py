"""Convert data/raw/3dshapes.h5 into data/processed/ (images, range maps, splits)."""

import json
import sys

from condinv.data import data_dir, prepare

if __name__ == "__main__":
    root = data_dir()
    stats = prepare(root / "raw" / "3dshapes.h5", root / "processed")
    (root / "processed" / "stats.json").write_text(json.dumps(stats, indent=1))
    json.dump({k: v for k, v in stats.items() if k != "range_hist_0_40"}, sys.stdout, indent=1)
