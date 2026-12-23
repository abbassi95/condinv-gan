"""The images stored for the figures must agree with the numbers printed next to them."""

import json
from pathlib import Path

import numpy as np
import pytest

OUT = Path(__file__).resolve().parents[1] / "outputs"
NUM = json.loads((OUT / "figure_data.json").read_text())
IMG = np.load(OUT / "figure_data.npz")


@pytest.mark.parametrize("name", ["demo", "percentiles", "sweep", "fail_worst"])
@pytest.mark.parametrize("method", ["baseline", "proposed"])
def test_printed_object_errors(name, method):
    out, real, core = (IMG[f"{name}/{k}"] for k in (method, "real", "core"))
    e = np.abs(out.astype(np.float64) - real).mean(-1)
    mae = (e * core).sum((1, 2)) / core.sum((1, 2))
    assert np.allclose(mae, NUM[name][f"mae_{method}"], atol=1e-3)


def test_per_hue_errors_agree_with_the_test_protocol():
    """All nine hues per image and one random hue per image estimate the same mean."""
    res = json.loads((OUT / "test_eval_retrained.json").read_text())
    for method, key in (("baseline", "sel_base"), ("proposed", "sel_l2")):
        a = np.mean(NUM["per_hue_object_mae"][method], 1)
        b = [r["val_tgt_obj_mae"] for r in res if r["run"].startswith(key)]
        assert np.allclose(a, b, atol=0.3)
