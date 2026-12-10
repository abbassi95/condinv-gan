import numpy as np
import torch

from condinv.data import N_HUES, hue_vector
from condinv.models import Generator
from condinv.train import Config, generator_losses, sample_hues


def test_generator_shape_and_identity_at_init():
    G = Generator()
    x = torch.rand(4, 3, 64, 64) * 2 - 1
    c = torch.from_numpy(hue_vector(np.array([0, 3, 5, 9])))
    out = G(x, c)
    assert out.shape == x.shape
    assert torch.equal(out, x)  # zero-initialised output layer


def test_condition_changes_output_after_training_step():
    torch.manual_seed(0)
    G = Generator()
    x = torch.rand(8, 3, 64, 64) * 2 - 1
    core = torch.zeros(8, 64, 64, dtype=torch.bool)
    core[:, 20:44, 20:44] = True
    table = torch.from_numpy(hue_vector(np.arange(N_HUES)))
    hue_idx = torch.arange(1, 9)
    opt = torch.optim.Adam(G.parameters(), lr=1e-3)
    for _ in range(3):
        loss, _, _ = generator_losses(G, x, core, hue_idx, table, Config())
        opt.zero_grad()
        loss.backward()
        opt.step()
    a = G(x[:1], table[[2]])
    b = G(x[:1], table[[6]])
    assert (a - b).abs().max() > 1e-4
    # every parameter receives a gradient
    loss, _, _ = generator_losses(G, x, core, hue_idx, table, Config())
    opt.zero_grad()
    loss.backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in G.parameters())


def test_sample_hues():
    gen = torch.Generator().manual_seed(0)
    h = sample_hues(100_000, 0.25, gen, "cpu")
    assert abs((h == 0).float().mean().item() - 0.25) < 0.01
    counts = torch.bincount(h[h > 0], minlength=N_HUES)[1:].float()
    assert counts.min() / counts.max() > 0.95


def test_identity_requests_only_get_identity_loss():
    G = Generator()
    x = torch.rand(4, 3, 64, 64) * 2 - 1
    core = torch.ones(4, 64, 64, dtype=torch.bool)
    table = torch.from_numpy(hue_vector(np.arange(N_HUES)))
    _, logs, _ = generator_losses(G, x, core, torch.zeros(4, dtype=torch.long), table, Config())
    assert logs["cond"] == 0 and logs["delta"] == 0 and logs["chroma"] == 0


def test_health_checks():
    from condinv.train import health

    good = {"iter": 5000, "val_hue_acc": 1.0, "val_valid_frac": 0.99, "val_bg_mae": 0.2, "val_ring_mae": 0.5,
            "val_identity_mae": 0.02, "d_real": 0.5, "d_fake": -0.5, "auc_src_vs_target": 0.6}
    assert health(good, Config(variant="grl")) == []
    # the stopped GRL run at 5k iterations
    bad = dict(good, val_hue_acc=0.80, val_bg_mae=9.1, val_ring_mae=16.8, auc_src_vs_target=1.0)
    fails = health(bad, Config(variant="grl"))
    assert len(fails) == 4 and any("auc_src_vs_target" in f for f in fails)
    # the target-hue AUC is a check only for the GRL variants
    assert not any("auc" in f for f in health(bad, Config(variant="plain")))
    assert any("auc" in f for f in health(bad, Config(variant="score_inv")))
    assert any("diverging" in f for f in health(dict(good, d_real=1e3), Config(variant="plain")))
    assert any("nan" in f for f in health(dict(good, val_bg_mae=float("nan")), Config()))


def test_full_hue_mask_covers_the_object_border():
    import colorsys
    core = torch.zeros(2, 64, 64, dtype=torch.bool)
    core[:, 20:44, 20:44] = True
    hue_idx = torch.tensor([3, 3])
    table = torch.from_numpy(hue_vector(np.arange(N_HUES)))
    # interior has the requested hue, the 1 px border is still red
    img = torch.zeros(2, 3, 64, 64)
    img[:, :, 20:44, 20:44] = torch.tensor(colorsys.hsv_to_rgb(0.0, 1, 1))[:, None, None] * 2 - 1
    img[:, :, 21:43, 21:43] = torch.tensor(colorsys.hsv_to_rgb(0.3, 1, 1))[:, None, None] * 2 - 1
    x = torch.zeros(2, 3, 64, 64)
    G = lambda v, c: img
    _, eroded, _ = generator_losses(G, x, core, hue_idx, table, Config(hue_mask="eroded"))
    _, full, _ = generator_losses(G, x, core, hue_idx, table, Config(hue_mask="full"))
    assert eroded["cond"] < 1e-4
    assert full["cond"] > 0.05
