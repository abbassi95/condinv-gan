# condinv-gan

A conditional GAN that learns to generate a target condition from data of the source condition only.
It is tested on toy images: the generator is trained with red objects, has to recolour them to nine other
hues, and is then compared with real images of those hues, which it never saw as training samples.

<p align="center">
  <img src="docs/assets/demo.gif" width="100%" alt="A red test object and a requested hue go into the trained generator. The generated image appears next to the real image of that hue. Red is the only object colour in the training images.">
</p>

<p align="center"><sub>Test images and outputs of the selected model, with errors in the middle half of the test
split. <a href="docs/assets/demo.mp4">MP4</a></sub></p>

## Key findings

- Every requested hue is reached on the test split (hue accuracy 1.000 for all six models), without a
  training image of an object in that hue.
- Adding a discriminator that only ever sees red objects, with the round trip it needs, lowers the object
  error from 18.5 to 16.3 and the edge error from 29.0 to 23.2 grey levels. Every seed of the proposed model is
  better than every seed of the baseline.
- The gain is moderate. Shading does not clearly improve, the baseline is slightly better for the two hues next to
  red, and a hue replacement in HSV without any learning is much better inside the object (7.2).
- The best checkpoint can be found without target images, from the hue loss on the whole object.

## Motivation

In structural health monitoring, measurements of the intact structure are easy to get and measurements of
damage are rare. A generator for damaged-state signals therefore has to learn from intact-state data and
from knowledge about the damage. The difficulty is that generated damage signals cannot be checked against
real ones in most cases.

This repository moves the problem to images where the answer is known. In
[3D Shapes](https://github.com/google-deepmind/3d-shapes) every scene exists with the object in ten hues. Red
plays the part of the intact state, the other nine hues play the part of damage, and the real images of
those hues are kept for evaluation. The results are about the training method on these images. They do not
show that it works on guided-wave signals. In a first check on such data, described in
[docs/findings.md](docs/findings.md), the generator was only as good as a simple physics model.

## Relation to KE-GAN

[KE-GAN](https://github.com/abbassi95/KE-GAN) first trains a GAN on intact-state signals and then adds a loss
between a target condition and the same quantity computed on the generated signal. Its discriminator knows
only the intact state, so it rejects an output that reaches the target condition, and the two losses pull in
opposite directions. The same conflict appears here when the discriminator judges the recoloured image
directly: it scored every real image of another colour below every real red one (AUC 1.000).

| | KE-GAN | this repository |
|---|---|---|
| generator input | noise and target condition | real source sample and target condition |
| training | two phases | one phase |
| condition loss | MSE between target and computed condition | fixed hue measurement, per pixel, on the clipped output |
| discriminator sees | intact-state data and generated target-state data | source-condition samples only: real, identity outputs, round trips |
| round trip | none | back to the source condition, through a noisy channel |

## Method

<p align="center">
  <img src="docs/assets/overview.svg" width="100%" alt="Diagram of one training step: condition losses on the output y, round trip back to red judged by the discriminator, identity pass, and path consistency with a stop-gradient on the direct path.">
</p>

<p align="center"><sub>One training step. All five passes use the same generator.
<a href="docs/assets/overview.pdf">PDF</a></sub></p>

The generator is a residual U-Net, y = G(x, c), conditioned on the requested hue c through FiLM layers. Four
fixed functions act on y: the hue of every object pixel, the mean chroma, the size of the change, and the
valid value range. The output is then clipped, noise is added, and G maps it back to red. The result must
equal x, and only this red image is shown to the discriminator D. For a quarter of the batch the request is
red itself, and D sees the output directly. A second hue b adds the path loss: going to b over c must give the
same image as going there directly, and the direct image gets no gradient.

D is thus trained on red objects alone, and colour does not help it to tell real from generated. Its
gradient reaches a recoloured y only through the second pass. The baseline uses the four condition losses
and the identity loss, without round trip, path loss and discriminator.

<p align="center">
  <img src="docs/assets/method.gif" width="100%" alt="The training step of the diagram above, computed in seven steps with the intermediate images and loss values of one test image.">
</p>

<p align="center"><sub>The same diagram, step by step, with the intermediate images and loss values of one test
image. <a href="docs/assets/method.mp4">MP4</a></sub></p>

## Quantitative results

<p align="center">
  <img src="docs/assets/results.svg" width="100%" alt="Object, edge and image error and shading correlation of the proposed model, the baseline and the HSV simulator, and object error for each requested hue.">
</p>

Test split of 4800 scenes, each with one random target hue; mean and standard deviation over three seeds,
errors in grey levels from 0 to 255.

| | object MAE | edge MAE | image MAE | shading correlation |
|---|---|---|---|---|
| baseline | 18.5 (0.3) | 29.0 (0.8) | 3.18 (0.02) | 0.604 (0.004) |
| proposed | 16.3 (0.4) | 23.2 (0.5) | 2.79 (0.03) | 0.611 (0.009) |
| HSV simulator, no learning | 7.2 | 62.3 | 2.90 | 0.969 |

The proposed model has a lower object, edge and image error than the baseline for every seed. The shading
ranges overlap. By hue, it is better for seven of nine; for orange and magenta the baseline is better by about
one grey level. The HSV simulator replaces the hue of the object pixels, which is how these images differ
in the first place. It is far better inside the object and far worse at its edge. No such
simulator exists for damage in a structure.

Training for longer makes both models worse after about 4000 iterations, because the outermost object pixels
drift back to red. The hue loss on the whole object, which needs no target image, is lowest near the same
point. Training keeps that checkpoint and stops after five evaluations without a lower value.

<p align="center">
  <img src="docs/assets/selection.svg" width="100%" alt="Selection criterion and object error during training for three seeds of both models. The selected checkpoints lie close to the lowest object error.">
</p>

<p align="center">
  <img src="docs/assets/training.gif" width="100%" alt="Outputs of the proposed model after each of 20 epochs, with the object error and the selection criterion.">
</p>

<p align="center"><sub>Proposed model, seed 0, after every epoch. <a href="docs/assets/training.mp4">MP4</a></sub></p>

## Qualitative results

<p align="center">
  <img src="docs/assets/comparison.svg" width="100%" alt="Input, baseline, proposed model, ground truth, enlarged details and error maps for test requests at the 10th, 50th, 90th and 99th percentile of the error.">
</p>

The four requests were chosen by their rank in the test split, not by eye. Most of the remaining error of
both models is a dark or reddish outline and missing highlights. The proposed model has the weaker outline.

<p align="center">
  <img src="docs/assets/hue_sweep.gif" width="100%" alt="Two test objects at each of the nine requested hues, with error maps and the mean error for the hue.">
</p>

<p align="center"><sub>Two scenes at all nine hues. <a href="docs/assets/hue_sweep.mp4">MP4</a></sub></p>

## Ablation studies

| change | result |
|---|---|
| no discriminator, round trip and path loss kept | about the same errors as the baseline, which points to the discriminator as the source of the gain |
| no noise in the round trip | cyan, the hue opposite red, is never learned |
| hue loss up to the object border | the outline takes the colour, but it spreads into the surroundings |
| D judges the recoloured image, with gradient reversal on the hue | D still separates red from other hues; unstable or worse than the baseline |
| D judges the recoloured image, with equal mean score per hue | D shrinks its scores; trains like the baseline |

These are single runs on validation images, except the third (two seeds) and the fourth (two settings). Numbers are in
[docs/experiments.md](docs/experiments.md).

## Failure cases and limitations

<p align="center">
  <img src="docs/assets/failures.svg" width="100%" alt="Four failure cases with input, generated image, ground truth, error map and detail.">
</p>

- The images are synthetic, 64 x 64 pixels, and the condition is a single number that can be measured exactly.
- The object mask used by the losses and by the checkpoint selection is computed from the images of a scene
  at all ten hues. No target image is a training sample, but this mask would not be available in this form
  with source data alone.
- Three seeds are enough to see the difference in object and edge error, and too few for a finer
  comparison.
- D is not blind to colour. Its scores for real red and real recoloured images differ to a varying degree
  during training; colour is only irrelevant for the task it is trained on.
- What the condition does not measure is not controlled. Here it is the object border, for time of flight it
  would be the signal outside the scattered wave packet.

## Reproducibility

Install [PyTorch](https://pytorch.org) with CUDA first (2.14 was used), then:

```
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev,figures]"
.venv/Scripts/python -m pytest
```

All figures can be rebuilt from the stored outputs in `outputs/`, without the data set, checkpoints or a GPU
([docs/figures.md](docs/figures.md)):

```
python scripts/figures/build.py
```

Data (about 270 MB download, 6.1 GB after conversion), training and evaluation:

```
curl -L -o data/raw/3dshapes.h5 https://storage.googleapis.com/3d-shapes/3dshapes.h5
python scripts/prepare_data.py
python scripts/train.py name=sel_base_s0 seed=0 gamma=0.3
python scripts/train.py name=sel_l2_s0 seed=0 gamma=0.3 variant=loop ckpt_every=600
python scripts/eval_targets.py --split=test runs/sel_base_s0 runs/sel_l2_s0
```

In the code and the experiment log the proposed model is called `loop` or L2. The checkpoints are not part of
the repository.

| | |
|---|---|
| [docs/experiments.md](docs/experiments.md) | every run, in the order they were made |
| [docs/findings.md](docs/findings.md) | the method and simple transforms on guided-wave and other data |
| [docs/figures.md](docs/figures.md) | how the figures are made, and the earlier versions |
| `src/condinv/` | data, condition measurement, models, training |
| `scripts/` | training, evaluation, analysis, figures |

## Citation and references

If you use this code, please cite the KE-GAN paper it builds on:

```bibtex
@article{abbassi2026kegan,
  author  = {Abbassi, Abderrahim and R{\"o}mgens, Niklas and Grie{\ss}mann, Tanja and Rolfes, Raimund},
  title   = {Simulation of damage-induced wave propagation in composites using knowledge-embedded
             generative adversarial networks for structural health monitoring},
  journal = {Structural Health Monitoring},
  volume  = {25},
  number  = {6},
  pages   = {4397--4419},
  year    = {2026},
  doi     = {10.1177/14759217251377871}
}
```

The images are from 3D Shapes (C. Burgess and H. Kim, 2018, Apache-2.0). The code is under the MIT license,
see [LICENSE](LICENSE).
