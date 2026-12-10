import numpy as np
import pytest
import torch
from matplotlib.colors import rgb_to_hsv as mpl_rgb_to_hsv

from condinv import data as D
from condinv.conditions import (
    chroma_loss, circular_error, condition_loss, erode, evaluate_hue, mean_chroma, measure_hue,
    pixel_hue_loss, vector_to_hue,
)
from condinv.simulator import KINDS, hsv_to_rgb, rgb_to_hsv, simulate

needs_data = pytest.mark.skipif(
    not (D.data_dir() / "processed" / "images.npy").exists(), reason="run scripts/prepare_data.py"
)


def to_tensor(x_uint8):
    return torch.from_numpy(D.to_float(x_uint8)).permute(0, 3, 1, 2)


def to_uint8(x):
    return ((x.permute(0, 2, 3, 1).clamp(-1, 1) + 1) * 127.5).round().byte().numpy()


@pytest.fixture(scope="module")
def val():
    ds = D.ShapesData("val")
    tid = ds.tids[:300]
    return ds, tid, ds.mask_core(tid), ds.mask_changed(tid)


def test_hsv_roundtrip():
    rgb = torch.rand(4, 3, 8, 8, dtype=torch.float64)
    h, s, v = rgb_to_hsv(rgb)
    ref = mpl_rgb_to_hsv(rgb.permute(0, 2, 3, 1).numpy())
    assert np.allclose(h.numpy(), ref[..., 0]) and np.allclose(s.numpy(), ref[..., 1])
    assert torch.allclose(hsv_to_rgb(h, s, v), rgb)


@needs_data
def test_measure_hue_recovers_label(val):
    ds, tid, core, _ = val
    for h in range(D.N_HUES):
        x = to_tensor(ds.image(tid, np.full(len(tid), h)))
        est = vector_to_hue(measure_hue(x, torch.from_numpy(core)).numpy())
        assert np.abs(circular_error(est, h / D.N_HUES)).max() < 0.03, h


@needs_data
def test_evaluate_hue_recovers_label(val):
    ds, tid, core, _ = val
    for h in range(D.N_HUES):
        _, idx, frac = evaluate_hue(ds.image(tid, np.full(len(tid), h)), core)
        assert np.all(idx == h), h
        assert frac.min() > 0.8  # cyan objects have a few dark pixels


def test_measure_hue_gradcheck():
    torch.manual_seed(0)
    x = (torch.rand(2, 3, 6, 6, dtype=torch.float64) * 2 - 1).requires_grad_()
    mask = torch.zeros(2, 6, 6, dtype=torch.float64)
    mask[:, 1:5, 1:5] = 1
    assert torch.autograd.gradcheck(lambda y: measure_hue(y, mask), (x,), eps=1e-7, atol=1e-5)


@needs_data
def test_gradient_stays_in_mask_and_reaches_target(val):
    ds, tid, core, _ = val
    x = to_tensor(ds.source(tid[:8])).requires_grad_()
    mask = torch.from_numpy(core[:8])
    target = torch.from_numpy(D.hue_vector(np.full(8, 4)))  # green
    condition_loss(measure_hue(x, mask), target).sum().backward()
    assert x.grad.abs().sum((1,))[~mask].max() == 0
    # plain gradient descent on the pixels must reach the target hue
    y = x.detach().clone().requires_grad_()
    opt = torch.optim.Adam([y], lr=0.02)
    for _ in range(300):
        opt.zero_grad()
        condition_loss(measure_hue(y, mask), target).mean().backward()
        opt.step()
        with torch.no_grad():
            y.clamp_(-1, 1)
    est = vector_to_hue(measure_hue(y.detach(), mask).numpy())
    assert np.abs(circular_error(est, 0.4)).max() < 0.02


@needs_data
def test_gaming_is_caught_by_evaluation_conditioner(val):
    """A grey object with a few saturated target-hue pixels satisfies the training conditioner only."""
    ds, tid, core, _ = val
    x = ds.source(tid[:20]).copy()
    rng = np.random.default_rng(0)
    for i in range(len(x)):
        ys, xs = np.nonzero(core[i])
        x[i, ys, xs] = 128  # grey, no chroma
        pick = rng.random(len(ys)) < 0.1
        x[i, ys[pick], xs[pick]] = (0, 255, 0)  # hue 1/3, closest grid value 0.3
    est = vector_to_hue(measure_hue(to_tensor(x), torch.from_numpy(core[:20])).numpy())
    assert np.abs(circular_error(est, 1 / 3)).max() < 0.01  # training conditioner fooled
    _, _, frac = evaluate_hue(x, core[:20])
    assert frac.max() < 0.2  # evaluation conditioner reports too few valid pixels


@needs_data
@pytest.mark.parametrize("kind", KINDS)
def test_simulator(val, kind):
    ds, tid, core, changed = val
    n = 50
    x = to_tensor(ds.source(tid[:n]))
    hue_idx = np.arange(n) % 9 + 1
    out = simulate(x, torch.from_numpy(changed[:n]), torch.from_numpy(hue_idx / D.N_HUES), kind)
    diff = (out - x).abs().amax(1).numpy()
    if kind == "bleed":
        assert diff[~changed[:n]].max() > 0.1
        assert diff[~D.dilate(changed[:n], 3)].max() == 0
    else:
        assert diff[~changed[:n]].max() == 0
    if kind != "bleed":
        _, idx, _ = evaluate_hue(to_uint8(out), core[:n])
        assert np.mean(idx == hue_idx) == 1.0


def test_hsv_simulator_identity():
    torch.manual_seed(0)
    h = torch.zeros(3, 8, 8)
    x = hsv_to_rgb(h, torch.ones_like(h), torch.rand(3, 8, 8) * 0.5 + 0.5) * 2 - 1
    out = simulate(x, torch.ones(3, 8, 8, dtype=torch.bool), torch.zeros(3), "hsv")
    assert torch.allclose(out, x, atol=1e-6)


@needs_data
def test_chroma_loss_small_on_real_targets(val):
    ds, tid, core, _ = val
    mask = torch.from_numpy(core)
    c_src = mean_chroma(to_tensor(ds.source(tid)), mask)
    for h in range(1, D.N_HUES):
        c_tgt = mean_chroma(to_tensor(np.stack([ds.image(t, h) for t in tid])), mask)
        assert chroma_loss(c_tgt, c_src).mean() < 0.05


@needs_data
def test_dark_object_caught_by_chroma_loss_and_fixed_by_its_gradient(val):
    """The failure of the first V2 run: right hue direction, dark object."""
    ds, tid, core, _ = val
    x = to_tensor(ds.source(tid[:8]))
    mask = torch.from_numpy(core[:8])
    target = torch.from_numpy(D.hue_vector(np.full(8, 4)))
    dark = simulate(x, mask, torch.full((8,), 0.4), "hsv")
    dark = torch.where(mask[:, None], (dark + 1) * 0.15 - 1, dark)  # V scaled by 0.15
    c_src = mean_chroma(x, mask)
    assert condition_loss(measure_hue(dark, mask), target).max() < 0.01
    assert chroma_loss(mean_chroma(dark, mask), c_src).min() > 0.7
    assert (evaluate_hue(to_uint8(dark), core[:8])[2] < 0.2).all()
    y = dark.clone().requires_grad_()
    opt = torch.optim.Adam([y], lr=0.02)
    for _ in range(300):
        opt.zero_grad()
        (condition_loss(measure_hue(y, mask), target)
         + chroma_loss(mean_chroma(y, mask), c_src)).mean().backward()
        opt.step()
        with torch.no_grad():
            y.clamp_(-1, 1)
    assert chroma_loss(mean_chroma(y.detach(), mask), c_src).max() < 0.05
    _, idx, frac = evaluate_hue(to_uint8(y.detach()), core[:8])
    assert (idx == 4).all() and frac.min() > 0.8


def test_erode():
    m = torch.zeros(1, 10, 10, dtype=torch.bool)
    m[0, 2:8, 3:9] = True
    e = erode(m)
    assert e.sum() == 4 * 4 and e[0, 3:7, 4:8].all()
    assert erode(torch.ones(1, 5, 5, dtype=torch.bool)).sum() == 9  # image border counts as outside


@needs_data
def test_pixel_hue_loss_small_on_real_targets(val):
    ds, tid, core, _ = val
    mask = erode(torch.from_numpy(core))
    for h in range(D.N_HUES):
        x = to_tensor(np.stack([ds.image(t, h) for t in tid]))
        req = torch.from_numpy(D.hue_vector(np.full(len(tid), h)))
        assert pixel_hue_loss(x, mask, req).mean() < 0.005


@needs_data
def test_two_hue_object_caught_by_pixel_loss_and_fixed_by_its_gradient(val):
    """The failure of the second V2 run: half green, half blue measures as cyan on average."""
    ds, tid, core, _ = val
    x = to_tensor(ds.source(tid[:8]))
    mask = torch.from_numpy(core[:8])
    target = torch.from_numpy(D.hue_vector(np.full(8, 5)))  # cyan
    cols = torch.arange(64)[None, None, :] < 32
    split = torch.where(cols[:, None], simulate(x, mask, torch.full((8,), 0.4), "hsv"),
                        simulate(x, mask, torch.full((8,), 0.6), "hsv"))
    assert condition_loss(measure_hue(split, mask), target).max() < 0.05
    assert pixel_hue_loss(split, erode(mask), target).min() > 0.03
    y = split.clone().requires_grad_()
    opt = torch.optim.Adam([y], lr=0.02)
    for _ in range(300):
        opt.zero_grad()
        pixel_hue_loss(y, erode(mask), target).mean().backward()
        opt.step()
        with torch.no_grad():
            y.clamp_(-1, 1)
    assert pixel_hue_loss(y.detach(), erode(mask), target).max() < 0.005


def test_out_of_range_values_gain_nothing_when_clipped():
    """With the measurement on the clipped output, pushing a channel past the range has zero gradient."""
    x = torch.full((1, 3, 4, 4), -0.5)
    x[:, 1] = 1.5  # green channel out of range
    x.requires_grad_()
    mask = torch.ones(1, 4, 4, dtype=torch.bool)
    req = torch.from_numpy(D.hue_vector(np.array([3])))
    pixel_hue_loss(x.clamp(-1, 1), mask, req).sum().backward()
    assert (x.grad[:, 1] == 0).all()
