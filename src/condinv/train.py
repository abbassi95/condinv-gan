"""Training loop for the generator, with or without a discriminator.

Variants: "nod" (V2, no discriminator), "plain" (V1, discriminator without condition head),
"grl" (V4, condition head on fakes only, behind a gradient reversal layer), "grl_all" (V3, condition
head on fakes and reals; reals all have the source hue, a negative control), "score_inv" (no
condition head; a penalty makes D's mean realism score on fakes equal for every measured hue),
"loop" (D sees only source-hue images: reals, identity outputs, and recoloured outputs sent back to the
source hue by G through a noisy channel; plus loop and path consistency losses).
"""

from __future__ import annotations

import copy
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .conditions import (
    chroma_loss, condition_loss, erode, evaluate_hue, mean_chroma, measure_hue, pixel_hue_loss,
)
from .data import N_HUES, ShapesData, hue_vector
from .discriminator import Discriminator, grl_schedule, measured_hue_class
from .models import Generator


@dataclass
class Config:
    name: str = "v2_nod"
    variant: str = "nod"  # "nod", "plain", "grl", "grl_all", "score_inv" or "loop", see the module docstring
    iters: int = 20_000
    batch: int = 64
    lr: float = 2e-4
    betas: tuple = (0.0, 0.99)
    ema: float = 0.999
    pi_id: float = 0.25  # fraction of identity requests
    alpha: float = 1.0  # condition loss (hue)
    hue_loss: str = "pixel"  # "pixel": every object pixel (mask eroded 1 px); "mean": mean hue vector
    hue_mask: str = "eroded"  # mask of the "pixel" hue loss: "eroded" (object minus its 1 px border) or "full"
    clip_measure: bool = True  # measure the condition on the output clipped to [-1, 1]
    chroma_weight: float = 1.0  # object chroma should match the source
    # The first V2 run is hue_loss=mean clip_measure=false chroma_weight=0, the second chroma_weight=1.
    beta: float = 1.0  # identity loss
    gamma: float = 1.0  # L1 on the change, non-identity requests
    range_weight: float = 1.0  # penalty for outputs outside [-1, 1] (fixed, not tuned)
    # discriminator (not used by "nod"); starting values, not tuned
    adv_weight: float = 0.1  # weight of the generator's adversarial loss
    d_lr: float = 2e-4
    r1_gamma: float = 0.1  # R1 penalty on reals
    r1_every: int = 16  # lazy R1: computed every r1_every D steps, scaled by r1_every
    cond_head_weight: float = 1.0  # cross-entropy of the condition head
    cond_head_sn: bool = False  # spectral norm on the condition head (True in v4_grl_s0)
    cond_head_lr_mult: float = 5.0  # learning rate of the condition head relative to d_lr (1 in v4_grl_s0)
    score_inv_weight: float = 10.0  # weight of the per-hue score penalty ("score_inv"); not tuned
    loop_noise: float = 0.05  # std of the Gaussian noise added to an output before G reads it again ("loop")
    cyc_weight: float = 1.0  # L1 between source and source -> c -> source ("loop")
    path_weight: float = 1.0  # L1 between source -> a -> b and source -> b ("loop"), direct path detached
    n_probe: int = 1024  # val tuples (all 10 hues each) for the linear hue probe on D features
    grl_lambda: float = 1.0  # gradient reversal strength after warm-up
    grl_warmup: int = 2000  # iterations of the DANN ramp from 0 to grl_lambda
    seed: int = 0
    eval_every: int = 1000
    ckpt_every: int = 0  # also keep a snapshot ckpt_<iter>.pt (G, G_ema, D) every this many iterations (0: off);
    # 600 iterations are one epoch of the 38400 training sources at batch 64
    monitor_from: int = 5000  # health checks count from here; earlier they are printed only
    stop_after_fails: int = 3  # stop after this many failing evaluations in a row (0: never stop)
    # Checkpoint selection without target images: best.pt is the evaluation with the lowest val_cond_loss
    # (mean hue on the whole object mask) from select_from on, among those with val_hue_acc >= 0.95.
    # Training ends after patience evaluations without a new lowest value (0: run all iters).
    select_from: int = 2000
    patience: int = 5
    n_val: int = 1024
    out_dir: str = "runs"
    extra: dict = field(default_factory=dict)


class GPUData:
    """Source images and masks of one split, kept on the GPU as uint8/bool."""

    def __init__(self, split: str, device, n: int | None = None):
        ds = ShapesData(split)
        tids = ds.tids if n is None else ds.tids[:n]
        self.ds, self.tids = ds, tids
        self.x = torch.from_numpy(ds.source(tids)).to(device).permute(0, 3, 1, 2).contiguous()
        self.core = torch.from_numpy(ds.mask_core(tids)).to(device)
        self.changed = torch.from_numpy(ds.mask_changed(tids)).to(device)
        self.background = torch.from_numpy(ds.mask_background(tids)).to(device)

    def __len__(self):
        return len(self.tids)

    def images(self, idx):
        return self.x[idx].float() / 127.5 - 1


def sample_hues(n: int, pi_id: float, gen: torch.Generator, device) -> torch.Tensor:
    """Requested hue indices: 0 (identity) with probability pi_id, otherwise uniform over 1..9."""
    target = torch.randint(1, N_HUES, (n,), generator=gen, device=device)
    ident = torch.rand(n, generator=gen, device=device) < pi_id
    return torch.where(ident, torch.zeros_like(target), target)


def noisy_channel(y: torch.Tensor, sigma: float, gen: torch.Generator | None = None) -> torch.Tensor:
    """Clip to [-1, 1] and add Gaussian noise. Used between two generator passes so that the second
    pass can only read what the first one stored at an amplitude well above sigma."""
    y = y.clamp(-1, 1)
    if sigma > 0:
        y = y + sigma * torch.randn(y.shape, generator=gen, device=y.device)
    return y


def generator_losses(G, x, core, hue_idx, hue_table, cfg: Config, D=None, gen=None):
    """Returns (total loss, dict of logged terms, output). With D, adds the adversarial loss on the
    clipped output, which is what the discriminator sees. In "loop", D judges the identity output for
    identity requests and source -> c -> source for the others, so it only sees the source hue."""
    c = hue_table[hue_idx]
    out = G(x, c)
    ident = hue_idx == 0
    tgt = ~ident
    change = (out - x).abs().mean((1, 2, 3))
    # Clipping passes no gradient for out-of-range pixels, so going out of range gains nothing.
    seen = out.clamp(-1, 1) if cfg.clip_measure else out
    if cfg.hue_loss == "pixel":
        if cfg.hue_mask not in ("eroded", "full"):
            raise ValueError(cfg.hue_mask)
        l_cond = pixel_hue_loss(seen, erode(core) if cfg.hue_mask == "eroded" else core, c)
    elif cfg.hue_loss == "mean":
        l_cond = condition_loss(measure_hue(seen, core), c)
    else:
        raise ValueError(cfg.hue_loss)
    l_cond = l_cond[tgt].mean() if tgt.any() else out.sum() * 0
    l_chroma = chroma_loss(mean_chroma(seen, core), mean_chroma(x, core))
    l_chroma = l_chroma[tgt].mean() if tgt.any() else out.sum() * 0
    l_id = change[ident].mean() if ident.any() else out.sum() * 0
    l_delta = change[tgt].mean() if tgt.any() else out.sum() * 0
    l_range = torch.relu(out.abs() - 1).mean()
    total = (cfg.alpha * l_cond + cfg.chroma_weight * l_chroma + cfg.beta * l_id + cfg.gamma * l_delta
             + cfg.range_weight * l_range)
    logs = {"cond": l_cond.item(), "chroma": l_chroma.item(), "id": l_id.item(), "delta": l_delta.item(),
            "range": l_range.item()}
    adv_in = out
    if cfg.variant == "loop":
        red = hue_table[torch.zeros_like(hue_idx)]
        back = G(noisy_channel(out, cfg.loop_noise, gen), red)
        l_cyc = (back - x).abs().mean((1, 2, 3))
        b_idx = torch.randint(1, N_HUES, hue_idx.shape, generator=gen, device=x.device)
        cb = hue_table[b_idx]
        with torch.no_grad():
            direct = G(x, cb)
        two = G(noisy_channel(out, cfg.loop_noise, gen), cb)
        l_path = (two - direct).abs().mean((1, 2, 3))
        l_cyc = l_cyc[tgt].mean() if tgt.any() else out.sum() * 0
        l_path = l_path[tgt].mean() if tgt.any() else out.sum() * 0
        total = total + cfg.cyc_weight * l_cyc + cfg.path_weight * l_path
        logs.update(cyc=l_cyc.item(), path=l_path.item())
        adv_in = torch.where(ident[:, None, None, None], out, back)
    if D is not None:
        real_logit, _ = D(adv_in.clamp(-1, 1))
        l_adv = F.softplus(-real_logit).mean()  # non-saturating loss
        total = total + cfg.adv_weight * l_adv
        logs["g_adv"] = l_adv.item()
    return total, logs, out


def discriminator_losses(G, D, x_real, core_real, x_src, core_src, hue_idx, hue_table, cfg: Config,
                         lam: float, do_r1: bool = True, gen=None):
    """Returns (total D loss, dict of logged terms). D sees only clipped images. The condition labels
    are the measured hue of each image (measured_hue_class, no gradient)."""
    with torch.no_grad():
        fake = G(x_src, hue_table[hue_idx])
        if cfg.variant == "loop":
            back = G(noisy_channel(fake, cfg.loop_noise, gen), hue_table[torch.zeros_like(hue_idx)])
            fake = torch.where((hue_idx == 0)[:, None, None, None], fake, back)
        fake = fake.clamp(-1, 1)
    do_r1 = do_r1 and cfg.r1_gamma > 0
    real = x_real.detach().requires_grad_(do_r1)
    lr, cr = D(real, lam)
    lf, cf = D(fake, lam)
    l_adv = F.softplus(-lr).mean() + F.softplus(lf).mean()
    total = l_adv
    logs = {"d_adv": l_adv.item(), "d_real": lr.mean().item(), "d_fake": lf.mean().item()}
    if do_r1:
        (g,) = torch.autograd.grad(lr.sum(), real, create_graph=True)
        r1 = g.pow(2).sum((1, 2, 3)).mean()
        total = total + cfg.r1_gamma / 2 * cfg.r1_every * r1
        logs["r1"] = r1.item()
    if cfg.variant in ("grl", "grl_all"):
        y_f = measured_hue_class(fake, core_src, hue_table)
        if cfg.variant == "grl":
            l_c = F.cross_entropy(cf, y_f)
            acc = (cf.argmax(1) == y_f).float().mean()
        else:
            y_r = measured_hue_class(real.detach(), core_real, hue_table)
            logits, y = torch.cat([cf, cr]), torch.cat([y_f, y_r])
            l_c = F.cross_entropy(logits, y)
            acc = (logits.argmax(1) == y).float().mean()
        total = total + cfg.cond_head_weight * l_c
        logs.update(d_cond=l_c.item(), d_cond_acc=acc.item(), grl_lambda=lam)
    elif cfg.variant == "score_inv":
        pen = hue_score_spread(lf, measured_hue_class(fake, core_src, hue_table))
        total = total + cfg.score_inv_weight * pen
        logs["d_hue_spread"] = pen.item()
    elif cfg.variant == "loop":
        logs["d_fake_src_frac"] = (measured_hue_class(fake, core_src, hue_table) == 0).float().mean().item()
    elif cfg.variant != "plain":
        raise ValueError(cfg.variant)
    return total, logs


def update_selection(state: dict, rec: dict, cfg: Config) -> tuple[bool, bool]:
    """Updates state ({"best", "best_iter", "wait"}) with one evaluation record. Returns (new best,
    stop now)."""
    if rec["iter"] < cfg.select_from or rec["val_hue_acc"] < 0.95:
        return False, False
    if rec["val_cond_loss"] < state["best"]:
        state.update(best=rec["val_cond_loss"], best_iter=rec["iter"], wait=0)
        return True, False
    state["wait"] += 1
    return False, bool(cfg.patience) and state["wait"] >= cfg.patience


def hue_score_spread(scores: torch.Tensor, hue_class: torch.Tensor) -> torch.Tensor:
    """Variance over the hue classes present of the mean score per class (0 if fewer than 2 classes).

    Used on fakes only: reals all have the source hue, and equalising them with the fakes would
    remove the real/fake signal itself.
    """
    classes = hue_class.unique()
    if len(classes) < 2:
        return scores.sum() * 0
    means = torch.stack([scores[hue_class == c].mean() for c in classes])
    return means.var(unbiased=False)


# Health thresholds, fixed before the runs. Quality: the V2 baseline (v2_pixel_s0) passes all of them
# from 5k iterations; the pass fraction of real images is at least 0.88.
HEALTH = {
    "val_hue_acc": (">=", 0.95),
    "val_valid_frac": (">=", 0.88),
    "val_bg_mae": ("<=", 1.0),
    "val_ring_mae": ("<=", 3.0),
    "val_identity_mae": ("<=", 1.0),
}
GRL_HEALTH = {"auc_src_vs_target": ("<=", 0.75)}  # the claim of the condition-invariant variants
INVARIANT_VARIANTS = ("grl", "grl_all", "score_inv")
# "loop": D must only see source-hue images. The round-trip threshold is a guess made before the first
# run (identity requests reach about 0.02 grey levels in the baseline); the shading threshold is the
# baseline's own value (v2_pixel_s0, set in LOOP_SHADING_BASELINE). Each check counts from its iteration.
LOOP_HEALTH = {
    "d_fake_src_frac": (">=", 0.95, 0),
    "val_rt_mae_s0": ("<=", 3.0, 5000),
    "val_shading_corr": (">=", None, 10000),
}
LOOP_SHADING_BASELINE = 0.51  # lowest baseline value at 20k over seeds 0-2 (0.56, 0.51, 0.52); was 0.553 (seed 0 only)
DIVERGENCE_LIMIT = 20.0  # |mean D logit| above this counts as divergence


def health(rec: dict, cfg: Config) -> list[str]:
    """Failed checks for one evaluation record, as readable strings (empty list: all passed)."""
    fails = []
    for k, v in rec.items():
        if isinstance(v, float) and not np.isfinite(v):
            fails.append(f"{k} is {v}")
    for k in ("d_real", "d_fake"):
        if k in rec and abs(rec[k]) > DIVERGENCE_LIMIT:
            fails.append(f"{k}={rec[k]:.1f} (|D logit| > {DIVERGENCE_LIMIT:g}, diverging)")
    checks = dict(HEALTH)
    if cfg.variant in INVARIANT_VARIANTS:
        checks.update(GRL_HEALTH)
    if cfg.variant == "loop":
        for k, (op, thr, start) in LOOP_HEALTH.items():
            if k == "val_shading_corr":
                thr = LOOP_SHADING_BASELINE
            if thr is not None and rec.get("iter", 0) >= start:
                checks[k] = (op, thr)
    for k, (op, thr) in checks.items():
        if k in rec and not (rec[k] >= thr if op == ">=" else rec[k] <= thr):
            fails.append(f"{k}={rec[k]:.3f} (want {op} {thr:g})")
    return fails


def auc(pos: torch.Tensor, neg: torch.Tensor) -> float:
    """P(score of a random pos > score of a random neg), ties count half."""
    d = pos[:, None] - neg[None, :]
    return ((d > 0).float() + 0.5 * (d == 0).float()).mean().item()


@torch.no_grad()
def validate_d(D, G, val: GPUData, val_targets: torch.Tensor, hue_table, seed: int = 123) -> dict:
    """Discriminator diagnostics on val. val_targets are real images of the val tuples in other hues;
    they are used only here, never in training.

    auc_src_vs_target: P(D scores a real source above a real target-hue image). 0.5 means D does not
    penalise the condition; near 1 means it treats every non-source hue as fake.
    auc_src_vs_fake: P(D scores a real source above a generated image).
    d_hue_spread_fake / d_hue_spread_real: standard deviation over hues of the mean D score, on fakes
    (by measured hue) and on real images (sources and targets, by true hue).
    """
    D.eval()
    gen = torch.Generator(device=val.x.device).manual_seed(seed)
    hues = torch.randint(1, N_HUES, (len(val),), generator=gen, device=val.x.device)
    s_src, s_tgt, s_fake, acc, m_fake = [], [], [], [], []
    for s in range(0, len(val), 256):
        b = torch.arange(s, min(s + 256, len(val)), device=val.x.device)
        x = val.images(b)
        fake = G(x, hue_table[hues[b]]).clamp(-1, 1)
        s_src.append(D(x)[0])
        s_tgt.append(D(val_targets[b].float() / 127.5 - 1)[0])
        lf, cf = D(fake)
        s_fake.append(lf)
        m = measured_hue_class(fake, val.core[b], hue_table)
        m_fake.append(m)
        acc.append(cf.argmax(1) == m)
    D.train()
    src, tgt, fake = torch.cat(s_src), torch.cat(s_tgt), torch.cat(s_fake)
    real_scores = torch.cat([src, tgt])
    real_hues = torch.cat([torch.zeros_like(hues), hues])
    return {"auc_src_vs_target": auc(src, tgt), "auc_src_vs_fake": auc(src, fake),
            "d_cond_acc_val": torch.cat(acc).float().mean().item(),
            "d_hue_spread_fake": hue_score_spread(fake, torch.cat(m_fake)).sqrt().item(),
            "d_hue_spread_real": hue_score_spread(real_scores, real_hues).sqrt().item()}


def probe_hue(D, probe_imgs: torch.Tensor, n_steps: int = 500, seed: int = 0) -> float:
    """Hue information left in D's trunk features: accuracy of a fresh linear classifier on real images.

    probe_imgs is (tuples, 10, 3, 64, 64) uint8, real images of every hue (evaluation only). The probe
    is trained on the first 2/3 of the tuples and tested on the rest. Chance is 0.1; an untrained
    trunk gives about 0.99 with 1024 tuples; with 300 the probe is too noisy to use.
    """
    D.eval()
    with torch.no_grad():
        x = probe_imgs.flatten(0, 1).float() / 127.5 - 1
        f = torch.cat([D.features(x[i:i + 500]) for i in range(0, len(x), 500)])
    D.train()
    n_tr = 2 * len(probe_imgs) // 3
    f = f.view(len(probe_imgs), N_HUES, -1)
    y = torch.arange(N_HUES, device=f.device).expand(len(probe_imgs), -1)
    mu, sd = f[:n_tr].mean((0, 1)), f[:n_tr].std((0, 1)) + 1e-6
    f = (f - mu) / sd
    xtr, ytr, xte, yte = f[:n_tr].flatten(0, 1), y[:n_tr].flatten(), f[n_tr:].flatten(0, 1), y[n_tr:].flatten()
    gen = torch.Generator(device=f.device).manual_seed(seed)
    w = (torch.randn(f.shape[-1], N_HUES, generator=gen, device=f.device) * 1e-3).requires_grad_()
    b = torch.zeros(N_HUES, device=f.device, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=1e-2)
    with torch.enable_grad():
        for _ in range(n_steps):
            opt.zero_grad()
            (F.cross_entropy(xtr @ w + b, ytr) + 1e-3 * w.pow(2).sum()).backward()
            opt.step()
    with torch.no_grad():
        return ((xte @ w + b).argmax(1) == yte).float().mean().item()


def shading_corr(out: torch.Tensor, tgt: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Per image Pearson correlation of log total intensity between out and tgt inside mask.

    For a matte object, intensity is albedo times shading, so inside a uniformly coloured object the
    log of the summed RGB intensity varies only with shading. A flattened shading lowers the value."""
    def logi(v):
        return torch.log((v + 1).sum(1) / 2 + 1e-2)
    a, b, m = logi(out), logi(tgt), mask.float()
    n = m.sum((1, 2)).clamp_min(1)
    a = a - (a * m).sum((1, 2), keepdim=True) / n[:, None, None]
    b = b - (b * m).sum((1, 2), keepdim=True) / n[:, None, None]
    cov = (a * b * m).sum((1, 2))
    return cov / ((a * a * m).sum((1, 2)).sqrt() * (b * b * m).sum((1, 2)).sqrt() + 1e-8)


@torch.no_grad()
def validate_targets(G, val: "GPUData", val_targets: torch.Tensor, target_hues: torch.Tensor, hue_table,
                     sigma: float = 0.05, seed: int = 321) -> dict:
    """Metrics against the real images of the val tuples in another hue (evaluation only, never used in
    training), and loop metrics. Errors in grey levels (0-255), averaged over RGB.

    val_tgt_obj_mae / val_tgt_img_mae / val_tgt_edge_mae: output vs real target on the object core,
    the whole image, and the object border (changed pixels outside the eroded core).
    val_shading_corr: see shading_corr, on the eroded core.
    val_rt_mae_s0/s1/s2: source -> target hue -> source, with channel noise 0, sigma and 2 sigma. A large
    rise with noise means the round trip relies on low-amplitude hidden detail.
    val_holonomy_mae: source -> a -> b -> source for random a, b (no noise).
    """
    G.eval()
    gen = torch.Generator(device=val.x.device).manual_seed(seed)
    zero = torch.zeros(len(val), dtype=torch.long, device=val.x.device)
    ha = torch.randint(1, N_HUES, (len(val),), generator=gen, device=val.x.device)
    hb = torch.randint(1, N_HUES, (len(val),), generator=gen, device=val.x.device)
    keys = ("obj", "img", "edge", "shade", "rt0", "rt1", "rt2", "hol")
    acc = {k: [] for k in keys}
    gl = lambda d: d.abs().mean(1) * 127.5
    for s in range(0, len(val), 256):
        b = torch.arange(s, min(s + 256, len(val)), device=val.x.device)
        x = val.images(b)
        t = val_targets[b].float() / 127.5 - 1
        core, ecore = val.core[b], erode(val.core[b])
        edge = val.changed[b] & ~ecore
        out = G(x, hue_table[target_hues[b]]).clamp(-1, 1)
        e = gl(out - t)
        acc["obj"].append((e * core).sum((1, 2)) / core.sum((1, 2)))
        acc["img"].append(e.mean((1, 2)))
        acc["edge"].append((e * edge).sum((1, 2)) / edge.sum((1, 2)).clamp_min(1))
        acc["shade"].append(shading_corr(out, t, ecore))
        red = hue_table[zero[b]]
        for k, sg in (("rt0", 0.0), ("rt1", sigma), ("rt2", 2 * sigma)):
            back = G(noisy_channel(out, sg, gen), red).clamp(-1, 1)
            acc[k].append(gl(back - x).mean((1, 2)))
        y = G(x, hue_table[ha[b]]).clamp(-1, 1)
        y = G(y, hue_table[hb[b]]).clamp(-1, 1)
        y = G(y, red).clamp(-1, 1)
        acc["hol"].append(gl(y - x).mean((1, 2)))
    G.train()
    m = {k: torch.cat(v).float().mean().item() for k, v in acc.items()}
    return {"val_tgt_obj_mae": m["obj"], "val_tgt_img_mae": m["img"], "val_tgt_edge_mae": m["edge"],
            "val_shading_corr": m["shade"], "val_rt_mae_s0": m["rt0"], "val_rt_mae_s1": m["rt1"],
            "val_rt_mae_s2": m["rt2"], "val_holonomy_mae": m["hol"]}


@torch.no_grad()
def validate(G, val: GPUData, hue_table, seed: int = 123) -> dict:
    """Source-only validation metrics (no target-hue images are used)."""
    G.eval()
    gen = torch.Generator(device=val.x.device).manual_seed(seed)
    idx = torch.arange(len(val), device=val.x.device)
    hues = torch.randint(1, N_HUES, (len(val),), generator=gen, device=val.x.device)
    cond, pix, oor, acc, frac, bg, ring, ident, chr_ = ([] for _ in range(9))
    for s in range(0, len(val), 256):
        b = idx[s:s + 256]
        x = val.images(b)
        out = G(x, hue_table[hues[b]]).clamp(-1, 1)
        cond.append(condition_loss(measure_hue(out, val.core[b]), hue_table[hues[b]]))
        pix.append(pixel_hue_loss(out, erode(val.core[b]), hue_table[hues[b]]))
        raw = G(x, hue_table[hues[b]])
        oor.append(((raw.abs() > 1).any(1) & val.core[b]).float().sum((1, 2)) / val.core[b].sum((1, 2)))
        chr_.append(mean_chroma(out, val.core[b]) / mean_chroma(x, val.core[b]))
        u8 = ((out.permute(0, 2, 3, 1) + 1) * 127.5).round().byte().cpu().numpy()
        _, hidx, fr = evaluate_hue(u8, val.core[b].cpu().numpy())
        acc.append(torch.from_numpy(hidx == hues[b].cpu().numpy()))
        frac.append(torch.from_numpy(fr))
        diff = (out - x).abs().mean(1) * 127.5  # grey levels
        bgm = val.background[b]
        ringm = ~val.changed[b] & ~bgm
        bg.append((diff * bgm).sum((1, 2)) / bgm.sum((1, 2)))
        ring.append((diff * ringm).sum((1, 2)) / ringm.sum((1, 2)).clamp_min(1))
        out_id = G(x, hue_table[torch.zeros_like(hues[b])]).clamp(-1, 1)
        ident.append((out_id - x).abs().mean((1, 2, 3)) * 127.5)
    G.train()
    cat = lambda v: torch.cat([t.float().cpu() for t in v])
    return {
        "val_cond_loss": cat(cond).mean().item(),
        "val_pixel_hue_loss": cat(pix).mean().item(),
        "val_out_of_range_frac": cat(oor).mean().item(),
        "val_hue_acc": cat(acc).mean().item(),
        "val_valid_frac": cat(frac).mean().item(),
        "val_chroma_ratio": cat(chr_).mean().item(),
        "val_bg_mae": cat(bg).mean().item(),
        "val_ring_mae": cat(ring).mean().item(),
        "val_identity_mae": cat(ident).mean().item(),
    }


def train(cfg: Config) -> Path:
    device = torch.device("cuda")
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    run_dir = Path(cfg.out_dir) / cfg.name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=1))

    data = GPUData("train", device)
    val = GPUData("val", device, n=cfg.n_val)
    hue_table = torch.from_numpy(hue_vector(np.arange(N_HUES))).to(device)

    G = Generator().to(device)
    G_ema = copy.deepcopy(G).eval().requires_grad_(False)
    opt = torch.optim.Adam(G.parameters(), lr=cfg.lr, betas=cfg.betas)
    gen = torch.Generator(device=device).manual_seed(cfg.seed)
    D = opt_d = probe_imgs = None
    vh = np.random.default_rng(123).integers(1, N_HUES, len(val))
    val_targets = torch.from_numpy(val.ds.image(val.tids, vh)).to(device).permute(0, 3, 1, 2).contiguous()
    target_hues = torch.from_numpy(vh).to(device)
    if cfg.variant != "nod":
        D = Discriminator(cond_head_sn=cfg.cond_head_sn).to(device)
        head = list(D.cond_head.parameters())
        rest = [p for n, p in D.named_parameters() if not n.startswith("cond_head")]
        opt_d = torch.optim.Adam([{"params": rest}, {"params": head, "lr": cfg.d_lr * cfg.cond_head_lr_mult}],
                                 lr=cfg.d_lr, betas=cfg.betas)
        pt = val.tids[:cfg.n_probe]
        probe_imgs = torch.from_numpy(val.ds.image(np.repeat(pt, N_HUES), np.tile(np.arange(N_HUES), len(pt))))
        probe_imgs = probe_imgs.to(device).permute(0, 3, 1, 2).reshape(len(pt), N_HUES, 3, 64, 64).contiguous()

    start = 1
    sel = {"best": float("inf"), "best_iter": None, "wait": 0}
    ckpt_path = run_dir / "last.pt"
    if ckpt_path.exists():  # resume after an interruption
        ck = torch.load(ckpt_path, map_location=device)
        G.load_state_dict(ck["G"])
        G_ema.load_state_dict(ck["G_ema"])
        opt.load_state_dict(ck["opt"])
        if D is not None:
            D.load_state_dict(ck["D"])
            opt_d.load_state_dict(ck["opt_d"])
        gen.set_state(ck["gen"].cpu())
        sel = ck.get("select", sel)
        start = ck["iter"] + 1
        print(f"resuming from iteration {ck['iter']}", flush=True)
    log = open(run_dir / "log.jsonl", "a" if start > 1 else "w")
    t0 = time.time()
    n_fail = 0
    for it in range(start, cfg.iters + 1):
        idx = torch.randint(0, len(data), (cfg.batch,), generator=gen, device=device)
        x = data.images(idx)
        hue_idx = sample_hues(cfg.batch, cfg.pi_id, gen, device)
        d_logs = {}
        if D is not None:
            ridx = torch.randint(0, len(data), (cfg.batch,), generator=gen, device=device)
            lam = grl_schedule(it, cfg.grl_warmup, cfg.grl_lambda)
            d_loss, d_logs = discriminator_losses(G, D, data.images(ridx), data.core[ridx], x, data.core[idx],
                                                  hue_idx, hue_table, cfg, lam,
                                                  do_r1=(it - 1) % cfg.r1_every == 0, gen=gen)
            opt_d.zero_grad(set_to_none=True)
            d_loss.backward()
            opt_d.step()
            D.requires_grad_(False)
        loss, logs, _ = generator_losses(G, x, data.core[idx], hue_idx, hue_table, cfg, D, gen=gen)
        logs.update(d_logs)
        if D is not None:
            D.requires_grad_(True)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            for p_ema, p in zip(G_ema.parameters(), G.parameters()):
                p_ema.lerp_(p, 1 - cfg.ema)
        if cfg.ckpt_every and it % cfg.ckpt_every == 0:  # independent of eval_every
            snap = {"G": G.state_dict(), "G_ema": G_ema.state_dict(), "iter": it}
            if D is not None:
                snap["D"] = D.state_dict()
            torch.save(snap, run_dir / f"ckpt_{it}.pt")
        if it % cfg.eval_every == 0 or it == cfg.iters:
            rec = {"iter": it, "sec": round(time.time() - t0, 1), **logs, **validate(G_ema, val, hue_table),
                   **validate_targets(G_ema, val, val_targets, target_hues, hue_table)}
            if D is not None:
                rec.update(validate_d(D, G_ema, val, val_targets, hue_table))
                rec["probe_hue_acc"] = probe_hue(D, probe_imgs)
            fails = health(rec, cfg)
            new_best, select_stop = update_selection(sel, rec, cfg)
            rec["selected_iter"] = sel["best_iter"]
            # before monitor_from only non-finite values and divergence count towards stopping
            counted = it >= cfg.monitor_from or any("diverging" in f or " is " in f for f in fails)
            n_fail = n_fail + 1 if fails and counted else 0
            rec["health"] = fails
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(json.dumps(rec), flush=True)
            tag = "OK" if not fails else ("FAIL" if counted else "not yet passing")
            print(f"health {it}: {tag}" + (": " + "; ".join(fails) if fails else ""), flush=True)
            ck = {"G": G.state_dict(), "G_ema": G_ema.state_dict(), "opt": opt.state_dict(),
                  "gen": gen.get_state(), "iter": it, "select": sel}
            if D is not None:
                ck.update(D=D.state_dict(), opt_d=opt_d.state_dict())
            torch.save(ck, ckpt_path)
            if new_best:
                snap = {k: ck[k] for k in ("G", "G_ema", "D") if k in ck}
                torch.save({**snap, "iter": it, "val_cond_loss": sel["best"], "config": asdict(cfg)},
                           run_dir / "best.pt")
            if select_stop:
                msg = (f"selection stop at iteration {it}: no lower val_cond_loss for {cfg.patience} "
                       f"evaluations; best.pt is iteration {sel['best_iter']}")
                print(msg, flush=True)
                (run_dir / "selection.txt").write_text(msg + "\n")
                break
            if cfg.stop_after_fails and n_fail >= cfg.stop_after_fails:
                msg = f"stopped at iteration {it}: {n_fail} failing evaluations in a row"
                (run_dir / "stopped.txt").write_text("\n".join([msg, *fails]) + "\n")
                print(msg, flush=True)
                log.close()
                return run_dir
    final = {"G": G.state_dict(), "G_ema": G_ema.state_dict(), "config": asdict(cfg)}
    if D is not None:
        final["D"] = D.state_dict()
    torch.save(final, run_dir / "final.pt")
    log.close()
    return run_dir
