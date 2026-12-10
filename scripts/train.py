"""Train one configuration. Overrides as key=value, e.g. python scripts/train.py name=g01 gamma=0.1"""

import json
import sys
from dataclasses import fields

from condinv.train import Config, train

if __name__ == "__main__":
    kw = {}
    types = {f.name: f.type for f in fields(Config)}
    for arg in sys.argv[1:]:
        k, v = arg.split("=", 1)
        if k not in types:
            raise SystemExit(f"unknown option {k}")
        kw[k] = v if types[k] == "str" else json.loads(v)
    train(Config(**kw))
