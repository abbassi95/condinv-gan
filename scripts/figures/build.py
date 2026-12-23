"""Builds all figures and animations from outputs/: python scripts/figures/build.py [name ...]

Names: demo, architecture, method, plots, images, sweep, training. Without names all are built, two at a
time (about two minutes). collect.py has to run first only if the checkpoints or the choice of images change.
"""

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ALL = ["demo", "architecture", "method", "plots", "images", "sweep", "training"]


def build(name):
    return subprocess.run([sys.executable, str(Path(__file__).with_name(f"{name}.py"))]).returncode


if __name__ == "__main__":
    with ThreadPoolExecutor(2) as pool:
        sys.exit(max(pool.map(build, sys.argv[1:] or ALL)))
