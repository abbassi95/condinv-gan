# condinv-gan

A test, on toy images, of a change to how KE-GAN is trained. The generator recolours the object in
3D Shapes images. Real training images exist only for a red object, the way KE-GAN has measurements
of the intact plate only, and the requested colour plays the part of the damage condition. Because
3D Shapes has every object in every colour, the generated images can be checked against real ones,
which is not possible for damage in KE-GAN.

<p align="center">
  <img src="docs/assets/demo.gif" width="860" alt="A red test image recoloured by the trained generator to each requested hue">
</p>

## Relation to KE-GAN

[KE-GAN](https://github.com/abbassi95/KE-GAN) (Abbassi et al., Structural Health Monitoring, 2026)
first trains a GAN on intact-state signals and then adds a condition loss, the squared difference
between a target condition (PCC or time of flight) and the same quantity computed on the generated
signal. Its discriminator is trained on intact-state data throughout. When the generator reaches
the target condition, its output no longer looks like the intact state, so the discriminator calls
it fake and the adversarial loss pulls back towards the intact state. On this dataset the same
effect is easy to see: in the `grl` and `score_inv` runs below, the discriminator scored every real
image of another colour below every real red image (AUC 1.000).

What this repository changes, and tests here:

| | KE-GAN | condinv-gan |
|---|---|---|
| generator input | noise and the target condition | a real source sample and the target condition |
| training | two phases | one phase |
| condition loss | MSE between target and computed condition | a fixed hue meter, per pixel, on the output clipped to the valid range |
| discriminator | intact-state data as real, generated target-state data as fake | sees only source-condition samples: real sources, identity outputs, and round trips back to the source |
| round trip | none | output, clipped and with noise, mapped back to the source condition must match the source |

Training also stops at the checkpoint with the lowest whole-object hue loss, which needs no target
data (see Results). The condition is still computed by a fixed, non-trainable measurement, as in
KE-GAN, and no target-condition sample is used in training. The colour simulator in
`src/condinv/simulator.py` is used for comparison only.

## Method

<p align="center">
  <img src="docs/assets/overview.gif" width="880" alt="The four generator passes for one training image">
</p>

The discriminator only ever compares real red images with red reconstructions (x_back), so it cannot
use colour as a shortcut for spotting generated images and push the generator back to red.

For a request of hue c the generator gives y = G(x, c). Its losses are

- hue loss: every coloured object pixel of the clipped y must have hue c (1 - cos of the hue angle,
  weighted by chroma, on the object mask eroded by 1 px);
- chroma loss: the mean object chroma must stay that of the source;
- change penalty (weight 0.3): L1 between y and x;
- identity loss on 25% of the batch, where the requested hue is the source hue;
- range penalty on output values outside [-1, 1];
- cycle loss: x_back = G(clip(y) + noise, red) must equal x (noise standard deviation 0.05);
- path loss: G(clip(y) + noise, b) must equal G(x, b) for a second random hue b;
- adversarial loss (weight 0.1): D compares real red images with x_back, and with y itself for identity
  requests.

D never sees an image of another hue, so the colour cannot tell real from fake. Its gradient reaches
y only through the second generator pass. The noise between the two passes stops the generator from
hiding the source colour in y at low amplitude and reading it back. This model is called L2 below
(`variant=loop`; L1 and L3 are the ablations in the experiment log). The baseline is the same
generator trained with only the first five losses.

The images in both animations come from the selected L2 checkpoint, for one test image. A static copy
of the diagram above is [docs/assets/overview.png](docs/assets/overview.png)
(`scripts/make_overview_gif.py`). The animation below goes through the same training step in more
detail, with the value of every loss term (`scripts/make_method_gif.py`).

<p align="center">
  <img src="docs/assets/method.gif" width="880" alt="Training workflow, step by step, on one test image">
</p>

## Results

Test split (4800 tuples, one random target hue each), with the checkpoint chosen by the stopping
rule, mean and standard deviation over three seeds. MAE in grey levels (0 to 255); shading is the
correlation of the log intensity inside the object with that of the real image.

| | object MAE | edge MAE | image MAE | shading |
|---|---|---|---|---|
| baseline | 18.5 (0.5) | 28.8 (1.4) | 3.12 (0.06) | 0.59 (0.02) |
| L2 | 16.6 (0.5) | 23.7 (0.9) | 2.83 (0.05) | 0.63 (0.02) |
| `hsv` simulator, no learning | 7.2 | 62.3 | 2.90 | 0.97 |

L2 is better than the baseline for every seed on object, edge and image MAE. In shading the ranges
just touch (L2 0.61 to 0.65, baseline 0.57 to 0.61). The `hsv` simulator replaces the hue of the
object pixels in HSV, which is exactly how these images differ, and it is much better than both GANs
inside the object and much worse at its edge. No such simulator exists for damage in a structure;
the dataset is used here to test the training method, where the right answer is known, not to
recolour images.

<p align="center">
  <img src="docs/assets/results.png" width="820" alt="Test-split results per seed">
</p>

Four test images at every requested hue: source, baseline, L2 and the real image of that hue.

<p align="center">
  <img src="docs/assets/hue_sweep.gif" width="760" alt="Generated and real images for each requested hue">
</p>

Training both models for longer makes them worse after about 4k iterations: the object's 1 px
border, which the hue loss does not cover, drifts back to red under the change penalty. Without
target images, the hue loss on the whole object mask (border included) finds this point. Training
keeps the checkpoint where it is lowest (`best.pt`) and stops after 5 evaluations without a new
lowest value.

<p align="center">
  <img src="docs/assets/selection.png" width="620" alt="Whole-object hue loss and object error during training">
</p>

Training of L2, seed 0, one frame per epoch (600 iterations), two objects at every requested hue
above the real images:

<p align="center">
  <img src="docs/assets/training.gif" width="860" alt="L2 training, one frame per epoch">
</p>

## What did not work

<p align="center">
  <img src="docs/assets/failures.png" width="820" alt="Failure cases">
</p>

- A discriminator that judges the recoloured output directly, with a condition head behind gradient
  reversal (`grl`) or with a penalty that equalises its mean score per hue (`score_inv`): D kept
  separating red from not red, and the runs failed or trained like the baseline.
- No noise between the two generator passes (L3): the generator hid information in its output, and
  cyan, the hue opposite red, was never learned. Red is a stationary point of the hue loss for a cyan
  request, and a red output also makes the round trip exact.
- Hue loss on the full object mask, to stop the red border: the colour then spreads into the pixels
  around the object. This edge detail was left there, since fixing it would tune the method to a
  property of these renders.
- The cycle and path losses without the discriminator (L1) give the same result as the baseline, so
  the gain comes from the source-only discriminator.

## What carries over to guided waves

- A discriminator trained only on intact-state data penalises any damage signature. Showing it only
  intact-state samples, including round trips back to the intact state, removed the corresponding
  conflict here; whether it does so for signals is the next test.
- The noise between the two generator passes is needed; without it the round trip can be closed by
  hidden low-amplitude detail.
- Parts of the signal that the condition does not measure drift back to the source under the change
  penalty, as the object border did here. For time of flight this would be the parts of the signal
  outside the scattered wave packet.
- A target-free stopping rule is needed, and the condition loss computed over everything it can
  measure is a candidate.

## Installation and use

```
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"
.venv/Scripts/python -m pytest
```

Data (about 270 MB download, 6.1 GB after conversion):

```
curl -L -o data/raw/3dshapes.h5 https://storage.googleapis.com/3d-shapes/3dshapes.h5
python scripts/prepare_data.py
```

Training (`scripts/train.py` takes any `Config` field as key=value), test-split evaluation, and the
figures:

```
python scripts/train.py name=base_s0 seed=0 gamma=0.3
python scripts/train.py name=l2_s0 seed=0 gamma=0.3 variant=loop ckpt_every=600
python scripts/eval_targets.py --split=test runs/base_s0 runs/l2_s0
python scripts/make_figures.py sweep runs/l2_s0 runs/base_s0
```

Each evaluation runs health checks and a run stops after 3 failing evaluations in a row
(thresholds in `src/condinv/train.py`).

## Experiment log

The rest of this file is the record of every run, in the order they were made. Run names refer to
folders in `runs/`, which are not part of the repository.

### Data

3D Shapes (Burgess and Kim, 2018, Apache-2.0) has 480000 images of 64 x 64 pixels, one for every
combination of six factors. The condition is the object hue (10 values, 0.0 to 0.9). The other
five factors define a tuple; each of the 48000 tuples exists at all 10 hues, so every source image
has an exact target at any requested hue.

- Source condition: object hue 0 (red). Training reals are the source images of the train tuples.
- Split: tuples are split at random (seed 0) into 38400 train, 4800 val and 4800 test.
  Target-hue images of val and test tuples are used for evaluation only.
- Masks: for each tuple, the per-pixel range over the 10 hues (max over RGB) is stored in
  `ranges.npy`. `core` (range > 32) is the object interior, `changed` (range > 4) adds the
  antialiased border, and `background` (outside `changed` dilated by 3 px) is identical at all hues.
  Object interiors cover 260 to 977 pixels, median 550 (about 14% of the image).

Download and preparation (about 270 MB download, 6.1 GB after conversion):

```
curl -L -o data/raw/3dshapes.h5 https://storage.googleapis.com/3d-shapes/3dshapes.h5
python scripts/prepare_data.py
python scripts/plot_data_check.py
```

SHA256 of `3dshapes.h5`: `0a0f6ed98baff276a50f3a081a7434d788da63cb135a98189b2a5b5769be1785`.
The data directory can be moved with the `CONDINV_DATA_DIR` environment variable.

### Condition measurement

The condition is the HSV hue of the object, as defined by the dataset. Two fixed (not trained)
measurements are in `src/condinv/conditions.py`:

- `measure_hue` (training): chroma-weighted circular mean of the per-pixel hue vector inside the
  `core` mask. It is differentiable and gives the generator's condition loss. On 3000 real val
  images it is within 0.03 of the label (hue values are 0.1 apart).
- `evaluate_hue` (evaluation): circular median of the hue of pixels with S >= 0.5 and V >= 0.2,
  snapped to the 10 hue values, plus the fraction of mask pixels that passed the filter. It is
  correct on all 3000 real val images. A grey object with 10% saturated green pixels satisfies
  `measure_hue` but gives a pass fraction below 0.2 here, so the two together detect this way of
  gaming the training conditioner.

### Change simulators

`src/condinv/simulator.py` recolours the object of a real image without using any target-hue data.
`hsv` replaces the hue, `crude` also rescales V to keep the luma of each pixel, and `bleed` is
`crude` with the mask dilated by 3 px. Error against the paired targets of the test split
(`scripts/simulator_error.py`, MAE in 8-bit grey levels):

| method | MAE image | MAE object (core) | hue acc |
|---|---|---|---|
| no change | 15.97 | 115.5 | 0.000 |
| hsv | 2.89 | 7.2 | 1.000 |
| crude | 8.29 | 47.1 | 1.000 |
| bleed | 16.94 | 47.1 | 1.000 |

The crude error is largest for orange, yellow and cyan (object MAE 64, 85 and 83), which are much
brighter than red in the renders. `hsv` leaves a bright fringe on the antialiased border, because
border pixels mix object and background colour.

### Baseline without a discriminator (V2)

`scripts/train.py name=v2_nod_s0 gamma=0.3`: residual U-Net with FiLM, 50k iterations, batch 64,
losses `measure_hue` condition loss + L1 identity loss on 25% identity requests + 0.3 x L1 on the
change. The change weight was picked from a short sweep (0, 0.3, 1, 3) at 5k iterations.
EMA generator, 1024 val sources, random target hues:

| iteration | hue acc (`evaluate_hue`) | pass fraction | background MAE | ring MAE | identity MAE |
|---|---|---|---|---|---|
| 5k | 1.000 | 0.954 | 0.24 | 2.45 | 0.07 |
| 20k | 0.957 | 0.751 | 0.08 | 0.43 | 0.01 |
| 50k | 0.773 | 0.635 | 0.05 | 0.23 | 0.01 |

The training condition loss stays near zero throughout while the evaluation accuracy falls. The
samples (`runs/v2_nod_s0/samples.png`) show why: the generator gives the object the right hue
direction but makes it dark (low V and chroma). `measure_hue` is normalised to a unit vector, so it
ignores chroma, and a dark object is a smaller L1 change from a bright red source than a bright
target colour. The 5k sweep point was too early to show this.

Second run (`v2_chroma_s0`): same settings plus a loss on the mean object chroma relative to the
source (`chroma_loss`, weight 1). On real val images the mean object chroma of every hue is within
3% of the red source. The darkening is gone (pass fraction 0.99, chroma ratio 0.95), but hue
accuracy at 50k is 0.63, and 0.00 to 0.15 for hues 4 to 6. Two new ways around the measurement:

- About 45% of object pixels are outside [-1, 1]. Unclipped, every hue has condition loss below
  0.004; after clipping to valid pixel values, hues 4 to 6 are off by 0.08 to 0.21.
- The samples show the object split into a green part and a blue part. `measure_hue` averages hue
  vectors, so green plus blue measures as cyan.

Background MAE 0.10, ring MAE 0.36, identity MAE 0.02 grey levels.

Third run (`v2_pixel_s0`, the current defaults, 20k iterations): the hue and chroma losses are
computed on the output clipped to [-1, 1], and the hue loss is `pixel_hue_loss`, which requires
every coloured pixel to have the requested hue (chroma-weighted 1 - cos per pixel, object mask
eroded by 1 px; real val images score about 0.001, a half-green, half-blue object about 0.05).
Validation at 20k: hue accuracy 1.000 for every hue, pass fraction 0.99, chroma ratio 1.00,
background MAE 0.19, ring MAE 0.54, identity MAE 0.015. Against the real paired targets (1000 test
sources, 9 hues, MAE in grey levels):

| run | MAE image | MAE object (core) |
|---|---|---|
| `v2_nod_s0` (50k) | 10.27 | 73.3 |
| `v2_chroma_s0` (50k) | 9.17 | 65.3 |
| `v2_pixel_s0` (20k) | 3.16 | 21.3 |

For comparison, the `hsv` simulator gives 2.89 and 7.2 on the whole test split. The object error
is largest for green and cyan (37 and 28). The samples show a dark or red outline on the object,
where the 1 px border is not covered by the hue loss, and the shading looks flatter than in the
real images. 76% of object pixel values are outside [-1, 1] before clipping, by a median of 5 and
at most 68 grey levels: the generator overshoots to reach the clipped values. A discriminator must
therefore see the clipped output.

### Discriminator with gradient reversal (step 4)

`src/condinv/discriminator.py`: residual conv trunk, a realism head, and a condition head behind a
gradient reversal layer that predicts the measured hue (10 classes) of each fake. Variants in
`train.py`: `plain` (V1), `grl` (V4, condition head on fakes only), `grl_all` (V3). D sees only
clipped images; R1 every 16 steps; adversarial weight 0.1 (not tuned).

Without spectral normalisation the GRL run diverged within 1000 iterations: the trunk raised the
reversed cross-entropy by scaling its features up (feature norm about 8.5e6, against 27 for the
plain discriminator). Spectral normalisation alone did not stop it, because the features then grew
through the conv biases. The trunk now has spectral normalisation and no biases, and training is
stable.

First GRL run (`v4_grl_s0`, stopped at 17.5k of 20k): hue accuracy 0.84, background MAE 10.3,
ring MAE 21.0 grey levels, all much worse than the baseline without a discriminator. The
discriminator still scores every real source above every real target-hue image (AUC 1.000 at every
evaluation). The condition head is near chance on val fakes (0.16), but a linear probe trained on the
frozen trunk features still classifies the hue of real val images with accuracy 0.73 (0.97 for an
untrained trunk), and the mean realism logit is +0.73 for red and -2.5 to -4.2 for the other hues.
The samples show coloured streaks on the wall, a grey patch inside the object, and hues 1 and 9 left
red.

Second GRL run (`v4_grl_head_s0`): condition head without spectral normalisation and with 5 times
the learning rate. Stopped by the health checks at 7k iterations. D was unstable (mean real logit
250 at 1k, 62 at 3k, 27 at 7k), background MAE 32 to 52 and ring MAE 41 to 84 grey levels, hue
accuracy 0.49 to 0.78. The linear hue probe on D features stayed between 0.62 and 0.87, and the
source-versus-target AUC was 0.95 to 1.00 from 2k on. A stronger condition head did not remove the
hue dependence and made training less stable.

Training now runs health checks at every evaluation (thresholds in `train.py`, from the baseline
and real images) and stops after 3 failing evaluations in a row from 5k iterations on.

### Equal realism score per hue (`score_inv`)

No condition head. A penalty (weight 10) on the discriminator makes the mean realism score of the
fakes equal for every measured hue: it is the variance over hues of the per-hue mean score. The run
`v8_scoreinv_s0` was stopped at 7k by the AUC check (source versus real target: 1.000). The quality
checks passed (hue accuracy 1.0, pass fraction 0.989, background MAE 0.37, ring MAE 1.80, identity
MAE 0.032).

Mean D scores at 7k: real red sources +0.085, identity fakes +0.084 (AUC 0.50 against the
sources), real and generated images of every other hue about -0.11 (AUC real versus fake 0.45 to
0.54 per hue). D separates only red from not red and cannot tell real from fake within a hue. The
penalty did not prevent this because it depends on the scale of the scores: D shrank its logits to
about 0.1, where the red/not-red gap costs a penalty of 0.003. With such small logits the generator
gets almost no adversarial signal and trains like the baseline.

### Metrics against real targets

`validate_targets` in `train.py` is now logged at every evaluation of every run, and
`scripts/eval_targets.py` computes it for a saved run. It uses the 1024 val tuples, each with one
random target hue (the earlier tables used the test split). The real target images are used for
evaluation only. MAE in grey levels:

- object, whole image, and edge (changed pixels outside the eroded core) MAE against the real target;
- shading correlation: Pearson correlation of the log of the summed RGB intensity between output
  and real target inside the eroded core. For a matte object intensity is albedo times shading, so
  this depends on the shading only. A real source against its real target gives 0.93, an object
  filled with its mean colour 0.00;
- round-trip MAE: source to target hue and back to the source hue, with Gaussian noise of standard
  deviation 0, 0.05 and 0.1 added in between;
- loop MAE: source to hue a to hue b and back to the source hue.

The baseline rerun with these metrics (`v2_pixel_s0_metrics`, same settings as `v2_pixel_s0`)
ends at object MAE 21.5, edge MAE 35.4 and shading 0.56, the same as the first run. Its best values
are reached at 3k to 4k iterations (object MAE 16.0, shading 0.63) and get worse after that.

### Discriminator that sees only the source hue (`loop`)

The discriminator is never shown an image of another hue, so the colour cannot tell real from fake.
For a request of hue c (75% of the batch) the generator output y = G(x, c) is clipped, Gaussian noise
of standard deviation 0.05 is added, and the result is mapped back to the source hue:
x_back = G(y + noise, red). D compares real red images with x_back, and with y itself for identity
requests (25%). Its gradient reaches y through the second generator pass. Two more generator losses,
weight 1 each, act on the non-identity requests: L1 between x_back and x, and L1 between
G(y + noise, b) and G(x, b) for a random second hue b, with the direct path G(x, b) detached. The
noise limits how much information the generator can hide in y at low amplitude and read back. All
other losses and weights are those of the baseline (gamma 0.3, adversarial weight 0.1).

Three runs, seed 0:

- L2 (`l2_loop_s0`): as described, 20k iterations.
- L1 (`l1_cycle_s0`): adversarial weight 0, so only the two loop losses are added to the baseline.
  Paused at 8k (checkpoint kept).
- L3 (`l3_nonoise_s0`): no noise in the loop. Stopped by the health checks at 7k.

| run | iteration | object MAE | edge MAE | image MAE | shading | background MAE | ring MAE |
|---|---|---|---|---|---|---|---|
| baseline | 4k | 16.0 | 25.4 | 3.18 | 0.61 | 0.65 | 3.59 |
| L2 | 4k | 15.5 | 24.6 | 2.92 | 0.65 | 0.40 | 2.20 |
| baseline | 8k | 18.5 | 29.9 | | 0.57 | | |
| L1 | 8k | 18.5 | 29.4 | | 0.57 | | |
| L2 | 8k | 16.3 | 25.3 | | 0.61 | | |
| baseline | 20k | 21.5 | 35.4 | 3.17 | 0.56 | 0.17 | 0.48 |
| L2 | 20k | 17.8 | 28.6 | 2.87 | 0.57 | 0.29 | 0.77 |

L1 follows the baseline at every evaluation, so the loop losses alone do not change the result. L2
has lower object and edge errors than the baseline from 4k on, and the gap grows with training: both
runs get worse after about 4k, L2 more slowly. The shading advantage of L2 (0.65 against 0.61 at 4k)
is gone at 20k. Neither run reproduces the highlights on the capsules. L2 changes the background
and the ring around the object slightly more than the baseline. At 20k the round-trip MAE of L2 is
1.4 without noise and 2.0 with noise 0.05, and the loop MAE is 1.9 (baseline: 14.7, 18.1 and 17.7;
the baseline was never trained on its own outputs). The AUC of D for real red against real target
images varied between 0.2 and 0.84 during the run and was 0.72 at 20k: D is not colour-blind, but
colour plays no role in what it is trained on.

L3 learned every hue except the one opposite red: all requests for hue 5 (cyan) stayed red, which
gives hue accuracy 0.883. The pixel hue loss is 1 - cos of the hue angle, and its gradient is zero
at 180 degrees, so a red output for a cyan request is a stationary point of that loss; a red output
also makes the round trip exact and is what D accepts as real. L3 also hid information in y. At 5k
its round-trip MAE is 0.76 without noise and 4.23 with noise 0.05 (L2 at 5k: 2.22 and 4.12). L2,
with noise during training, learned hue 5 by 3k.

Repeated with seeds 1 and 2 (`v2_pixel_s1`, `v2_pixel_s2`, `l2_loop_s1`, `l2_loop_s2`; seed 0 of
the baseline is `v2_pixel_s0_metrics`). Mean and standard deviation over the three seeds:

| run | iteration | object MAE | edge MAE | image MAE | shading | background MAE | ring MAE |
|---|---|---|---|---|---|---|---|
| baseline | 4k | 16.5 (0.4) | 26.4 (0.8) | 3.18 (0.00) | 0.60 (0.01) | 0.59 (0.06) | 3.51 (0.17) |
| L2 | 4k | 16.0 (0.4) | 24.6 (0.2) | 2.96 (0.05) | 0.63 (0.02) | 0.39 (0.02) | 2.19 (0.10) |
| baseline | 8k | 19.0 (0.4) | 30.6 (0.5) | 3.05 (0.05) | 0.55 (0.01) | 0.33 (0.02) | 1.15 (0.08) |
| L2 | 8k | 16.5 (0.3) | 25.2 (0.2) | 2.86 (0.02) | 0.60 (0.01) | 0.33 (0.01) | 1.44 (0.03) |
| baseline | 20k | 21.9 (0.5) | 35.9 (0.5) | 3.24 (0.07) | 0.53 (0.02) | 0.18 (0.01) | 0.52 (0.03) |
| L2 | 20k | 18.3 (0.3) | 28.8 (0.2) | 2.92 (0.03) | 0.56 (0.02) | 0.28 (0.01) | 0.77 (0.01) |

At 8k and 20k every L2 seed has a lower object and edge MAE than every baseline seed. At 20k the
gain is 3.6 grey levels on the object and 7.1 on the edge, against a seed standard deviation of at
most 0.5. The shading correlation of L2 is higher than that of every baseline seed at 8k, but at 20k
the ranges overlap (L2 0.53 to 0.58, baseline 0.51 to 0.56). L2 changes the background and the ring
more than the baseline at 20k, and its identity MAE is 0.08 against 0.015 (threshold 1.0). The
baseline runs reach their lowest object and edge MAE at 3k to 4k, the L2 runs at 4k to 6k, and all
six get worse after that.

The shading health check of `loop` first used 0.553, the value of baseline seed 0 at 20k. Baseline
seeds 1 and 2 end at 0.51 and 0.52, so the threshold is now 0.51. `l2_loop_s1` was stopped at 14k
by the old threshold (0.539 at 14k) and resumed from its checkpoint with the new one.

### Decline after the best checkpoint, and checkpoint selection

`scripts/decline_analysis.py` splits the error against the real target into three regions for every
2k snapshot: the interior (object mask eroded by 1 px, where the hue loss is computed), the border
(the object mask minus the interior) and the outer band (changed pixels outside the object mask). It
also counts the coloured pixels whose hue is nearer to the source red than to the requested hue.

| run | iteration | interior MAE | border MAE | border pixels nearer red | outer band MAE |
|---|---|---|---|---|---|
| `v2_pixel_s1` | 4k | 11.8 | 39.4 | 0.55 | 10.3 |
| `v2_pixel_s1` | 20k | 14.0 | 61.8 | 0.82 | 5.5 |
| `l2_loop_s1` | 4k | 12.5 | 31.4 | 0.43 | 15.4 |
| `l2_loop_s1` | 20k | 12.7 | 45.7 | 0.65 | 8.4 |

Seed 2 gives the same picture. The interior error stays nearly constant after 4k; the decline is in
the 1 px border, which no hue loss covers and which drifts back to the source colour under the change
penalty. That is the red outline seen in the samples. In L2 it happens more slowly, which accounts for
most of its advantage at 20k.

Almost every quantity that can be computed without target images keeps improving after 4k (pixel
hue loss, background and ring MAE, identity MAE, round-trip MAE; Spearman correlation with the object
MAE between -0.75 and -1.00 from 3k on), so none of them marks the best checkpoint. The exception is
the mean-hue loss on the whole object mask (`val_cond_loss`), which includes the border. Choosing the
evaluation (from 2k, hue accuracy at least 0.95) with the lowest `val_cond_loss` gives:

| run | best object MAE (iteration) | selected iteration | object MAE | edge MAE | shading |
|---|---|---|---|---|---|
| baseline s0 | 16.00 (4k) | 5k | 16.71 | 26.48 | 0.592 |
| baseline s1 | 16.23 (3k) | 4k | 16.65 | 26.40 | 0.587 |
| baseline s2 | 16.86 (3k) | 5k | 17.45 | 28.20 | 0.572 |
| L2 s0 | 15.55 (4k) | 6k | 15.85 | 24.68 | 0.622 |
| L2 s1 | 15.88 (4k) | 5k | 15.91 | 24.41 | 0.613 |
| L2 s2 | 16.21 (6k) | 7k | 16.34 | 24.88 | 0.600 |

The selected checkpoint is within 0.7 grey levels of the best one in every run. At the selected
checkpoints L2 is better than the baseline on all three measures for every seed, but by less than at
20k: 0.9 grey levels on the object (16.0 against 16.9), 2.4 on the edge (24.7 against 27.0) and 0.03
in shading (0.61 against 0.58). The selection and the evaluation use the same 1024 val tuples; the
selected checkpoints have not yet been evaluated on the test split.

Training now uses this rule (`select_from=2000`, `patience=5` in `Config`). After every evaluation
from 2k on with hue accuracy at least 0.95, a new lowest `val_cond_loss` is saved as `best.pt`, and
training ends after 5 evaluations without one (`selection.txt` records where). `final.pt` is then the
last state, not the selected one. On the six runs above, any patience from 3 to 8 selects the same
checkpoint as the minimum over all 20k iterations, and patience 5 would have ended them between 9k and
12k. `scripts/eval_targets.py` uses `best.pt` when it exists. `patience=0` trains for all `iters`.

#### Hue loss on the whole object mask (`hue_mask=full`)

The first try at covering the border: the baseline with the pixel hue loss on the full object mask
instead of the eroded one (`b_fullmask_s1`, `b_fullmask_s2`). Both runs were stopped at 4k because
the edge MAE rose at every evaluation (s1: 32.7, 35.7, 37.7 from 2k to 4k) while the baseline's fell.

| run | iteration | interior MAE | border MAE | border pixels nearer red | outer band MAE | ring MAE | shading |
|---|---|---|---|---|---|---|---|
| `v2_pixel_s1` | 4k | 11.8 | 39.4 | 0.55 | 10.3 | 3.3 | 0.587 |
| `b_fullmask_s1` | 4k | 12.5 | 32.8 | 0.03 | 42.3 | 13.0 | 0.652 |
| `v2_pixel_s2` | 4k | 11.8 | 40.6 | 0.56 | 10.9 | 3.7 | 0.595 |
| `b_fullmask_s2` | 4k | 12.9 | 31.9 | 0.03 | 39.3 | 12.6 | 0.659 |

The border no longer stays red, but the requested colour now spreads into the pixels just outside the
object, and the outer band error is about four times the baseline's. The generator does not place the
object edge to the pixel: with the eroded mask it leaves the edge red, with the full mask it paints
past it. Shading correlation is higher in both runs; the reason is not known.

### Gradient size per loss term

`scripts/grad_balance.py` computes, for a saved run, the gradient of each weighted generator loss
term on the first output y (inside the changed region and outside it) and on the generator weights,
over 8 training batches. L2 at 20k:

| term | y, object | y, rest | weights |
|---|---|---|---|
| discriminator | 3.0e-3 | 2.9e-3 | 4.28 |
| chroma | 3.7e-3 | 0 | 1.64 |
| round trip | 0.3e-3 | 0.8e-3 | 0.81 |
| second hue path | 0.3e-3 | 0.7e-3 | 0.59 |
| range | 0.3e-3 | 0.3e-3 | 0.40 |
| identity | 0.9e-3 | 2.1e-3 | 0.34 |
| change (gamma) | 0.2e-3 | 0.4e-3 | 0.28 |
| hue | 0.4e-3 | 0 | 0.15 |

The adversarial term has the largest gradient on the weights, and on y it is as large outside the
object as inside, which fits the higher background and ring MAE of L2. The cosine between its weight
gradient and that of the hue loss is 0.04, so this discriminator does not work against the hue
loss. The hue loss and the change penalty point in opposite directions (cosine -0.69 in L2, -0.87 in
the baseline). The change penalty is small at 20k in both runs (weight gradient 0.25 to 0.28), so
it does not by itself explain the decline after 4k; only end-of-run checkpoints were available for
this. New runs keep a snapshot every 2k iterations (`ckpt_every`).

### Stopping rule in training, and the test split

Training with the stopping rule: `sel_base_s0` (baseline, seed 0) stopped at 9k and selected 4k;
`sel_l2_s0` (L2, seed 0, snapshot every epoch) stopped at 12k and selected 7k. The earlier seed 0
runs had selected 5k and 6k, so a rerun with the same seed is not identical. Seeds 1 and 2 were not
retrained: the rule was applied to the evaluations of their 20k runs at the iterations with a
snapshot (every 2k), which selects 4k and 6k for the baseline and 4k and 8k for L2
(`runs/sel2k_*`). `scripts/eval_targets.py --split=test` gives the numbers in Results; all records
are in `outputs/test_eval.json`, and the `hsv` simulator on the same images in
`outputs/test_eval_hsv.json`. At the same checkpoints the object MAE on the test split is 1.1 to 1.4
grey levels higher than on the validation images for the baseline and 0.6 to 0.7 higher for L2; the
edge MAE differs by about 1 in either direction.

## License

MIT, see [LICENSE](LICENSE). The 3D Shapes images are under Apache-2.0 (Burgess and Kim, 2018).
