"""Discriminator with a realism head and a condition head behind a gradient reversal layer (GRL).

The trunk maps an image to a feature vector. The realism head reads the features directly. The
condition head reads them through the GRL and is trained to predict the measured hue of the image
(10 classes). The head itself minimises its cross-entropy as usual, while the reversed gradient
pushes the trunk to remove hue information, so that the realism score cannot depend on the hue.

Every trunk and realism layer uses spectral normalisation, and the trunk convs have no bias. Without
this the trunk can raise the reversed cross-entropy without bound by scaling up its features: in a
1000-iteration test run the feature norm reached about 8.5e6 (27 with the plain discriminator) and
training diverged. Spectral normalisation alone does not stop it, because it leaves the biases free
and the features then grow through them. With both, the trunk maps 0 to 0 and every weight matrix
has spectral norm 1, so the features are bounded for images in [-1, 1]. The bound is loose (the
spectral norm of a conv's weight matrix is not the norm of the convolution): when only the trunk
ascends the reversed loss, the feature norm levels off at a few thousand instead of growing.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm

from .conditions import measure_hue
from .data import N_HUES


class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.lam * grad, None


def grad_reverse(x: torch.Tensor, lam: float) -> torch.Tensor:
    """Identity in the forward pass; multiplies the gradient by -lam in the backward pass."""
    return _GradReverse.apply(x, lam)


class DBlock(nn.Module):
    """Residual block that halves the resolution."""

    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.conv1 = spectral_norm(nn.Conv2d(cin, cin, 3, 1, 1, bias=False))
        self.conv2 = spectral_norm(nn.Conv2d(cin, cout, 3, 1, 1, bias=False))
        self.skip = spectral_norm(nn.Conv2d(cin, cout, 1, bias=False))

    def forward(self, x):
        h = F.leaky_relu(self.conv1(x), 0.2)
        h = F.avg_pool2d(F.leaky_relu(self.conv2(h), 0.2), 2)
        return (h + F.avg_pool2d(self.skip(x), 2)) / 2 ** 0.5


class Discriminator(nn.Module):
    def __init__(self, ch=(32, 64, 128, 256, 256), n_classes: int = N_HUES, cond_head_sn: bool = True):
        super().__init__()
        self.stem = spectral_norm(nn.Conv2d(3, ch[0], 3, 1, 1, bias=False))
        self.blocks = nn.Sequential(*[DBlock(ch[i], ch[i + 1]) for i in range(len(ch) - 1)])  # 64 -> 4
        feat = ch[-1] * 4 * 4
        self.realism = spectral_norm(nn.Linear(feat, 1))
        # The head minimises its loss, so it cannot inflate anything; spectral norm on it is optional.
        sn = spectral_norm if cond_head_sn else (lambda m: m)
        self.cond_head = nn.Sequential(sn(nn.Linear(feat, 256)), nn.LeakyReLU(0.2), sn(nn.Linear(256, n_classes)))

    def features(self, x: torch.Tensor) -> torch.Tensor:
        h = F.leaky_relu(self.stem(x), 0.2)
        return self.blocks(h).flatten(1)

    def forward(self, x: torch.Tensor, grl_lambda: float = 1.0):
        """Returns (realism logit (N,), condition logits (N, n_classes) computed through the GRL)."""
        f = self.features(x)
        return self.realism(f).squeeze(1), self.cond_head(grad_reverse(f, grl_lambda))


@torch.no_grad()
def measured_hue_class(x: torch.Tensor, mask: torch.Tensor, hue_table: torch.Tensor) -> torch.Tensor:
    """Label for the condition head: nearest of the 10 hues to the training measurement of x.

    Computed without gradient, so the label never passes a gradient back into the generator.
    """
    return (measure_hue(x, mask) @ hue_table.T).argmax(1)


def grl_schedule(it: int, warmup: int, lam: float) -> float:
    """DANN ramp: lam * (2 / (1 + exp(-10 p)) - 1) with p = it / warmup, constant lam after warmup."""
    if warmup <= 0:
        return lam
    p = min(it / warmup, 1.0)
    return lam * (2 / (1 + torch.exp(torch.tensor(-10.0 * p)).item()) - 1)
