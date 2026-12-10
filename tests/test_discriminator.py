import numpy as np
import pytest
import torch
import torch.nn.functional as F

from condinv.data import N_HUES, hue_vector
from condinv.discriminator import Discriminator, grad_reverse, grl_schedule, measured_hue_class
from condinv.models import Generator
from condinv.train import (
    Config, auc, discriminator_losses, generator_losses, health, noisy_channel, shading_corr,
)


@pytest.fixture
def setup():
    torch.manual_seed(0)
    G, D = Generator(), Discriminator()
    x = torch.rand(6, 3, 64, 64) * 2 - 1
    core = torch.zeros(6, 64, 64, dtype=torch.bool)
    core[:, 20:44, 20:44] = True
    table = torch.from_numpy(hue_vector(np.arange(N_HUES)))
    hue_idx = torch.tensor([0, 1, 3, 5, 7, 9])
    return G, D, x, core, table, hue_idx


def test_grad_reverse():
    x = torch.randn(5, requires_grad=True)
    y = grad_reverse(x, 0.7)
    assert torch.equal(y, x)
    (y * torch.arange(5.0)).sum().backward()
    assert torch.allclose(x.grad, -0.7 * torch.arange(5.0))


def test_condition_loss_reverses_trunk_gradient_only():
    """Through the GRL the trunk gets the negated gradient of the condition loss; the head does not."""
    torch.manual_seed(0)
    D = Discriminator().eval()  # eval: spectral norm does not update its power iteration between passes
    x = torch.rand(4, 3, 64, 64) * 2 - 1
    y = torch.tensor([0, 2, 4, 6])
    grads = {}
    for lam in (1.0, -1.0):  # -1 turns the GRL into a plain identity
        D.zero_grad()
        _, c = D(x, lam)
        F.cross_entropy(c, y).backward()
        grads[lam] = {n: p.grad.clone() for n, p in D.named_parameters() if p.grad is not None}
    trunk = [n for n in grads[1.0] if n.startswith(("stem", "blocks"))]  # names of spectral-norm weights too
    head = [n for n in grads[1.0] if n.startswith("cond_head")]
    assert trunk and head
    assert not any(n.startswith("realism") for n in grads[1.0])  # condition loss never reaches it
    for n in trunk:
        assert torch.allclose(grads[1.0][n], -grads[-1.0][n], atol=1e-6)
    for n in head:
        assert torch.allclose(grads[1.0][n], grads[-1.0][n], atol=1e-6)


@pytest.mark.parametrize("variant", ["plain", "grl", "grl_all", "score_inv", "loop"])
def test_discriminator_step_passes_no_gradient_to_generator(setup, variant):
    G, D, x, core, table, hue_idx = setup
    cfg = Config(variant=variant)
    loss, logs = discriminator_losses(G, D, x, core, x, core, hue_idx, table, cfg, lam=1.0)
    loss.backward()
    assert all(p.grad is None for p in G.parameters())
    assert all(p.grad is not None for p in D.realism.parameters())
    if variant == "loop":
        assert "d_fake_src_frac" in logs
    elif variant == "score_inv":
        assert "d_hue_spread" in logs and all(p.grad is None for p in D.cond_head.parameters())
    elif variant != "plain":
        assert "d_cond" in logs
        assert all(p.grad is not None for p in D.cond_head.parameters())


def test_condition_label_has_no_gradient(setup):
    G, _, x, core, table, hue_idx = setup
    out = G(x, table[hue_idx])
    y = measured_hue_class(out, core, table)
    assert not y.requires_grad and y.dtype == torch.long


def test_discriminator_sees_only_clipped_images(setup):
    G, D, x, core, table, hue_idx = setup
    torch.nn.init.constant_(G.out.bias, 3.0)  # pushes every output far out of range
    assert G(x, table[hue_idx]).abs().max() > 1.5
    seen = []
    D.register_forward_pre_hook(lambda m, args: seen.append(args[0].abs().max().item()))
    discriminator_losses(G, D, x, core, x, core, hue_idx, table, Config(variant="grl"), lam=1.0)
    D.requires_grad_(False)
    generator_losses(G, x, core, hue_idx, table, Config(variant="grl"), D)
    assert len(seen) == 3 and max(seen) <= 1.0


def test_generator_step_trains_generator_not_discriminator(setup):
    G, D, x, core, table, hue_idx = setup
    cfg = Config(variant="grl", alpha=0, chroma_weight=0, beta=0, gamma=0, range_weight=0)
    D.requires_grad_(False)
    loss, logs, _ = generator_losses(G, x, core, hue_idx, table, cfg, D)
    loss.backward()
    assert "g_adv" in logs
    assert all(p.grad is None for p in D.parameters())
    assert G.out.weight.grad is not None and G.out.weight.grad.abs().sum() > 0


def test_auc_and_schedule():
    assert auc(torch.tensor([2.0, 3.0]), torch.tensor([0.0, 1.0])) == 1.0
    assert auc(torch.tensor([1.0]), torch.tensor([1.0])) == 0.5
    assert grl_schedule(0, 2000, 1.0) == 0.0
    assert grl_schedule(2000, 2000, 1.0) > 0.99 and grl_schedule(10**6, 2000, 0.5) == pytest.approx(0.5, abs=1e-3)
    assert grl_schedule(5, 0, 0.3) == 0.3


def test_reversed_condition_loss_cannot_inflate_features():
    """Ascending the condition loss with the trunk (what the GRL does) stops growing the features.

    Without spectral norm and trunk biases they grow without limit (about 127000 after 200 steps
    with biases and still rising). Spectral norm of a conv weight matrix does not bound the conv
    operator norm exactly, so the bound is loose: the norm levels off at a few thousand.
    """
    torch.manual_seed(0)
    D = Discriminator()
    x = torch.rand(16, 3, 64, 64) * 2 - 1
    y = torch.randint(0, N_HUES, (16,))
    trunk = [p for n, p in D.named_parameters() if n.startswith(("stem", "blocks"))]
    opt = torch.optim.Adam(trunk, lr=1e-2)
    norms = []
    for i in range(200):
        opt.zero_grad()
        _, c = D(x, 1.0)
        F.cross_entropy(c, y).backward()  # only the trunk steps, on the reversed gradient
        opt.step()
        if i in (99, 199):
            with torch.no_grad():
                norms.append(D.features(x).norm(dim=1).max().item())
    assert norms[1] < 1e4 and norms[1] < 1.5 * norms[0]


def test_condition_head_options():
    assert not any("parametrizations" in n for n, _ in Discriminator(cond_head_sn=False).cond_head.named_parameters())
    assert any("parametrizations" in n for n, _ in Discriminator(cond_head_sn=True).cond_head.named_parameters())
    assert any("parametrizations" in n for n, _ in Discriminator(cond_head_sn=False).realism.named_parameters())


def test_probe_finds_hue_in_separable_features():
    from condinv.train import probe_hue

    class PixelD(torch.nn.Module):  # features = the pixels themselves
        def eval(self):
            return self

        def train(self, mode=True):
            return self

        def features(self, x):
            return x.flatten(1)

    torch.manual_seed(0)
    pattern = torch.randint(0, 200, (1, N_HUES, 3, 8, 8))  # one fixed pattern per class
    imgs = (pattern + torch.randint(0, 40, (60, N_HUES, 3, 8, 8))).byte()
    assert probe_hue(PixelD(), imgs) > 0.9
    shuffled = imgs.flatten(0, 1)[torch.randperm(60 * N_HUES)].view_as(imgs)  # labels carry nothing
    assert probe_hue(PixelD(), shuffled) < 0.3


def test_hue_score_spread():
    from condinv.train import hue_score_spread

    cls = torch.tensor([0, 0, 3, 3, 7])
    assert hue_score_spread(torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0]), cls) == 0
    # class means 1, 2, 4: variance 14/9
    assert hue_score_spread(torch.tensor([0.0, 2.0, 2.0, 2.0, 4.0]), cls).item() == pytest.approx(14 / 9)
    # spread within a class does not count, only between class means
    assert hue_score_spread(torch.tensor([-5.0, 5.0, 3.0, -3.0, 0.0]), cls) == 0
    assert hue_score_spread(torch.tensor([1.0, 2.0]), torch.tensor([4, 4])) == 0  # one class only


def test_score_penalty_pushes_class_means_together():
    """Gradient descent on the penalty alone equalises the mean scores of the hue classes."""
    from condinv.train import hue_score_spread

    torch.manual_seed(0)
    s = torch.randn(40).requires_grad_()
    cls = torch.arange(40) % 4
    opt = torch.optim.SGD([s], lr=1.0)
    for _ in range(200):
        opt.zero_grad()
        hue_score_spread(s, cls).backward()
        opt.step()
    assert hue_score_spread(s.detach(), cls) < 1e-6


def test_noisy_channel():
    y = torch.full((2000, 3, 4, 4), 5.0)
    assert torch.equal(noisy_channel(y, 0.0), torch.ones_like(y))
    n = noisy_channel(y, 0.1) - 1
    assert abs(n.std().item() - 0.1) < 0.005 and abs(n.mean().item()) < 0.005


def _stub_generator(x, c):
    """Output depends only on the requested hue: every pixel is c[:, 0]."""
    return x * 0 + c[:, :1, None, None]


def test_loop_discriminator_sees_only_source_hue_requests(setup):
    """In "loop", every fake D sees comes from a request for the source hue (hue 0): identity outputs,
    and recoloured outputs sent back to the source hue."""
    _, D, x, core, table, hue_idx = setup
    seen = []
    D.register_forward_pre_hook(lambda m, args: seen.append(args[0].detach().clone()))
    for variant in ("plain", "loop"):
        seen.clear()
        discriminator_losses(_stub_generator, D, x, core, x, core, hue_idx, table,
                             Config(variant=variant, loop_noise=0.0), lam=1.0, do_r1=False)
        fake = seen[1]
        if variant == "loop":
            assert torch.allclose(fake, table[0, 0].expand_as(fake))
        else:
            assert not torch.allclose(fake, table[0, 0].expand_as(fake))


def test_loop_generator_adversarial_loss_goes_through_round_trip(setup):
    G, D, x, core, table, hue_idx = setup
    cfg = Config(variant="loop", loop_noise=0.0, alpha=0, chroma_weight=0, beta=0, gamma=0, range_weight=0,
                 cyc_weight=0, path_weight=0)
    seen = []
    D.register_forward_pre_hook(lambda m, args: seen.append(args[0].detach().clone()))
    D.requires_grad_(False)
    loss, logs, out = generator_losses(G, x, core, hue_idx, table, cfg, D)
    loss.backward()
    with torch.no_grad():
        back = G(out.clamp(-1, 1), table[torch.zeros_like(hue_idx)])
        want = torch.where((hue_idx == 0)[:, None, None, None], out, back).clamp(-1, 1)
    assert torch.allclose(seen[0], want, atol=1e-5)
    assert {"cyc", "path", "g_adv"} <= logs.keys()
    assert all(p.grad is None for p in D.parameters())
    assert G.out.weight.grad.abs().sum() > 0


def test_loop_losses_are_zero_for_an_exact_round_trip(setup):
    """With G = identity and no noise, source -> c -> source and source -> a -> b equal their targets."""
    _, _, x, core, table, hue_idx = setup
    cfg = Config(variant="loop", loop_noise=0.0)
    _, logs, _ = generator_losses(lambda v, c: v.clamp(-1, 1), x, core, hue_idx, table, cfg)
    assert logs["cyc"] == 0 and logs["path"] == 0


def test_shading_corr():
    torch.manual_seed(0)
    t = torch.rand(4, 3, 16, 16) * 1.6 - 0.8
    m = torch.ones(4, 16, 16, dtype=torch.bool)
    darker = (t + 1) * 0.5 - 1  # every intensity halved: same shading, different albedo
    assert (shading_corr(darker, t, m) > 0.99).all()
    flat = torch.zeros_like(t)
    assert (shading_corr(flat, t, m).abs() < 1e-3).all()


def test_loop_health_checks_start_at_their_iteration():
    cfg = Config(variant="loop")
    rec = {"iter": 1000, "d_fake_src_frac": 0.5, "val_rt_mae_s0": 50.0, "val_shading_corr": 0.1}
    assert [f.split("=")[0] for f in health(rec, cfg)] == ["d_fake_src_frac"]
    rec["iter"] = 10000
    assert len(health(rec, cfg)) == 3
    assert health(rec, Config(variant="plain")) == []


def test_update_selection_keeps_lowest_cond_loss_and_stops_after_patience():
    from condinv.train import update_selection
    cfg = Config(select_from=2000, patience=2)
    st = {"best": float("inf"), "best_iter": None, "wait": 0}
    recs = [(1000, 0.95, 0.001), (2000, 0.90, 0.001), (3000, 1.0, 0.02), (4000, 1.0, 0.01),
            (5000, 1.0, 0.03), (6000, 1.0, 0.01)]
    out = [update_selection(st, {"iter": i, "val_hue_acc": a, "val_cond_loss": c}, cfg) for i, a, c in recs]
    # 1000 is before select_from, 2000 fails the hue accuracy gate
    assert out == [(False, False), (False, False), (True, False), (True, False), (False, False), (False, True)]
    assert st["best_iter"] == 4000
    st = {"best": float("inf"), "best_iter": None, "wait": 0}
    never = Config(patience=0)
    res = [update_selection(st, {"iter": 2000 + i, "val_hue_acc": 1.0, "val_cond_loss": 1.0}, never)[1]
           for i in range(10)]
    assert not any(res)
