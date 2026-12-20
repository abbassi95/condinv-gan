# Where the method helps: four test cases

The method of this repository (called L2 in the README) trains a generator y = G(x, c) on samples of
one source condition only. A fixed measurement of the condition, a round trip back to the source and a
discriminator that sees source-condition samples only replace target-condition data. This page collects
four cases in which it, or a no-learning transform using the same knowledge, was compared with real
target-condition data. Two cases are on the toy and guided-wave data of the method; two are
no-training checks on data that could serve as a demonstration.

In all four cases a simple transform built from the same knowledge reaches most of what the real target
data shows. The learned generator matches that transform where both were run, and improves on it only
where the transform makes a systematic error that is visible in source-condition data.

## Overview

| case | source | target | knowledge | no-learning reference | result |
|---|---|---|---|---|---|
| 3D Shapes | red objects | other hues | hue of the object pixels | HSV hue replacement | L2 better than baseline; HSV better inside the object, L2 better at the edge |
| OGW damage | intact plate | 28 damage positions | time of flight and spreading of the scattered packet | physics model R1 | L2 equal to R1; same result without discriminator |
| OGW temperature | one temperature | other temperatures | time stretch | stretch and blending of baselines | blending of 5 baselines close to all 161; little left for a generator |
| NMC calendering | 0 bar electrode | 2000 bar electrode | porosity | particle growth | tortuosity within the variation between pieces; pores too wide |

## Case 1: 3D Shapes recolouring

Training images contain red objects only; the generator is asked for other hues and checked against the
real images of the same scene. Results on the test split, three seeds (details in the README):

| | object MAE | edge MAE | image MAE | shading |
|---|---|---|---|---|
| baseline (first five losses) | 18.5 | 28.8 | 3.12 | 0.59 |
| L2 | 16.6 | 23.7 | 2.83 | 0.63 |
| HSV simulator, no learning | 7.2 | 62.3 | 2.90 | 0.97 |

The round trip and the discriminator improve on the same generator without them for every seed. The HSV
simulator, which changes the hue exactly as the dataset was made, is much better inside the object.
L2 is better only on the 1 px object edge, where the simulator leaves a bright fringe that real red
images never show. The hue loss does not cover the edge, so the gain there comes from the
discriminator and the round trip.

## Case 2: guided-wave damage (OGW dataset 1, KE-GAN v2)

Branch `exp/loop-v2` of KE-GAN, `docs/results_loop.md`. The generator takes an intact measurement and a
damage position and is trained on intact measurements only. The condition is a copy of the
direct-wave packet of each path, placed at the time of flight via the damage, with an energy from
geometric spreading. In the excitation band (15 to 80 kHz), over the 28 measured damages:

| method | envelope contrast | spatial contrast |
|---|---|---|
| published KE-GAN TOF model | 0.07 | 0.08 |
| L2 with packet condition | 0.29 | 0.73 |
| same, without discriminator | 0.30 | 0.73 |
| physics model R1, no learning | 0.29 | 0.73 |
| noise limit | 0.57 | 1.03 |

The difference to R1 is -0.003 (-0.011 to 0.004) and -0.005 (-0.017 to 0.007). The generator reproduces
the knowledge and nothing beyond it, and the variant without discriminator gives the same numbers. An
earlier experiment on branch `exp/physics-anchored` with a residual generator on top of the physics
model gave the same picture: R1 was better than every trained variant. About 40 % of the measured
signature, which arrives after the first scattered packet, is not described by the condition and is not
generated.

## Case 3: guided-wave temperature compensation (no training)

OGW temperature measurements (two cycles of 161 intact measurements, four damage positions with 161
measurements each). There is no temperature label in the files; the time stretch of each measurement
against the first one is used instead. Scripts and results are in `Data/ogw_temp_spike` of the local KE-GAN data folder, not in this repository
(`baseline_stretch.py`, `leftover.py`, `blend.py`).

Moving a healthy baseline to another temperature by a time stretch leaves an error of 7 to 12 times the
repeat noise at large stretch differences. This error is systematic (correlation 0.89 between pairs at
the same pair of temperatures) and stays at 4.5 times the noise even with a delay and gain fitted per
path and time window on the target. Most of it is in the late arrivals and below 20 kHz.

Damage detection with a few real baselines (intact second cycle against all damaged measurements, AUC):

| real baselines | nearest, stretched | two nearest, stretched and blended | same, 20 kHz high-pass |
|---|---|---|---|
| 3 | 0.70 | 0.91 | 0.86 |
| 5 | 0.83 | 0.95 | 0.97 |
| 10 | 0.89 | 0.94 | 0.99 |
| 161 | 0.99 | | 1.00 |

Linear blending of the two stretched baselines around the target temperature removes most of the
systematic error; a weight fitted on the target improves the AUC by at most 0.01. With five baselines
and a high-pass, detection is close to that with all 161. A generator trained at one temperature gets no
information about the remaining error, so the case was not pursued. An earlier spike on the same data
(December 2026) also found that a damage signature moved across temperature by stretch and gain is
close to the noise floor, and that a loop model trained there was not better than the physics model for
localisation.

## Case 4: calendering of NMC cathodes (no training)

Data: Ebner et al. (2013), X-ray tomography of NMC cathodes with 90, 92, 94 and 96 wt% active material,
each calendered at 0, 300, 600 and 2000 bar (ETH Data Archive, doi:10.5905/ethz-iis-1, CC BY-NC-SA 2.0
CH). The binary volumes separate NMC particles from everything else, so carbon and binder count as pore
here. A 400 x 400 voxel crop of each electrode was used; tortuosity is computed by a finite-difference
diffusion solve on a 2x block average. Scripts and results are in `Data/nmc_calendering` of the same local folder
(`check_all.py`, `check_all.json`).

The 0 bar volume was taken to the porosity of the 2000 bar volume by growing the particles (threshold
on the distance to the solid). Nothing was fitted except the porosity. The noise floor is the difference
between the two real pieces at 0 and 300 bar, which are close in state. Relative errors against the
real 2000 bar volume:

| composition | porosity 0 to 2000 bar | tortuosity z, growth / noise | tortuosity x, growth / noise | mean pore distance, growth / noise |
|---|---|---|---|---|
| 90 wt% | 0.57 to 0.43 | 0.03 / 0.08 | 0.05 / 0.08 | 0.41 / 0.09 |
| 92 wt% | 0.58 to 0.42 | 0.00 / 0.07 | 0.06 / 0.07 | 0.39 / 0.16 |
| 94 wt% | 0.51 to 0.40 | 0.04 / 0.03 | 0.07 / 0.01 | 0.22 / 0.002 |
| 96 wt% | 0.45 to 0.39 | 0.05 / 0.02 | 0.03 / 0.01 | 0.14 / 0.06 |

Growth predicts the tortuosity to within 3 to 7 %, inside the noise floor for 90 and 92 wt% and up to a
few times above it for 94 and 96 wt%, whose floors are the smallest and come from a single pair of
pieces. The pores are too wide after growth in all four compositions (14 to 41 %), because growth fills
narrow gaps first while real calendering moves particles into the large pores. Whether this affects the
electrochemical performance was not tested. A first run on 94 wt% alone suggested a clear tortuosity
gap; it did not hold for the other compositions.

A variant that also scaled the thickness was dropped: the number of electrode slices is not a reliable
thickness (for 90 and 92 wt% the 2000 bar piece came out thicker than the 0 bar piece).

## Conclusions

With training data from one condition, the generator gets two kinds of information: the condition
measurement and what source-condition samples look like. It can therefore follow the knowledge and
remove artefacts that make the output unlike real data. It cannot learn changes that the knowledge
leaves out, because no source sample contains them. This is consistent with all four cases: the gain
over a no-learning transform appeared only on the 3D Shapes edge, where the transform's error is
visible as an artefact.

A demonstration would need all of the following:

1. no target-condition data for training;
2. no simulator or analytical transform that already gives realistic target data;
3. a condition that fixes most of the change;
4. real target-condition data for evaluation.

Points 1 and 4 work against each other, and none of the fields checked (guided waves, temperature
compensation, ground motions matched to a spectrum, bridge vibration, porous materials) met all four.

One competitor was not tested in any case: optimising each source sample directly, with the condition
loss and a penalty on the change, without a generator. It uses the same information except the
discriminator, and it would be the first reference for any new case.

## Limitations

The no-training checks in cases 3 and 4 compare simple transforms with real data; no generator was
trained there, so they show how much room a generator would have, not what it would achieve. The noise
floors in case 4 come from one pair of pieces per composition. The temperature case uses a fitted time
stretch in place of measured temperatures. Lengths in case 4 are in voxels.
