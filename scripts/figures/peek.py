"""Contact sheet of chosen times of an animation: python scripts/figures/peek.py demo 0.2,0.7,1.1 out.png [columns]"""

import importlib
import sys

from viz import *

if __name__ == "__main__":
    mod = importlib.import_module(sys.argv[1])
    cols = int(sys.argv[4]) if len(sys.argv) > 4 else 2
    ims = [Image.open(io.BytesIO(raster((c := mod.draw(float(t))).svg(), c.w))).convert("RGB") for t in sys.argv[2].split(",")]
    w, h = ims[0].size
    sheet = Image.new("RGB", (cols * (w + 20), -(-len(ims) // cols) * (h + 20)), "#888888")
    for i, a in enumerate(ims):
        sheet.paste(a, ((i % cols) * (w + 20), i // cols * (h + 20)))
    sheet.save(sys.argv[3])
