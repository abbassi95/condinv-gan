# Figures

All figures and animations of the README are built by the scripts in `scripts/figures/`:

```
python -m pip install -e ".[figures]"
python scripts/figures/build.py              # everything, about two minutes
python scripts/figures/build.py plots images # selected parts
```

| script | output in `docs/assets/` |
|---|---|
| `demo.py` | `demo.gif`, `.mp4` |
| `architecture.py` | `overview.svg`, `.pdf`, `.png` |
| `method.py` | `method.gif`, `.mp4` |
| `plots.py` | `results` and `selection` as `.svg`, `.pdf`, `.png` |
| `images.py` | `comparison` and `failures` as `.svg`, `.pdf`, `.png` |
| `sweep.py` | `hue_sweep.gif`, `.mp4` |
| `training.py` | `training.gif`, `.mp4` |

`peek.py` writes chosen times of an animation to one image, for checking. Colours, type sizes, the drawing
functions and the GIF and MP4 export are in `viz.py`.

## Data behind the figures

`collect.py` runs the checkpoints once and stores what the figures need in `outputs/figure_data.npz` (images)
and `outputs/figure_data.json` (numbers and logs). It needs the data set, `runs/` and a GPU, and takes about
three minutes. The images are the unprocessed uint8 network outputs at 64 x 64 pixels. The figures enlarge them
without interpolation, and the animations uncover or fade them against an empty frame but never blend two
images. `tests/test_figure_data.py` recomputes the printed errors from the stored images.

How the examples were chosen:

- demo: a sphere and a cube, drawn with a fixed seed among large objects whose errors at the three shown hues
  all lie between the 25th and 75th percentile of the test split for that hue;
- comparison: the 10th, 50th, 90th and 99th percentile of the object error of the proposed model, seed 0;
- failures d: the largest object error of the same ranking. Rows a to c show known failures of other runs on
  scenes that were already used in the first version of the figure;
- hue sweep and training: two fixed scenes, also from the first version.

The error by hue uses all 4800 test images at each hue. The test table uses one random hue per image, so its
mean differs slightly from the mean over hues.

## Style

Blue is the proposed model and the generator, orange the baseline, grey the simulator, purple the
discriminator, ochre a loss and dark pink a gradient. Methods also differ in marker shape. The three method and
network colours were checked for colour vision deficiencies. Error maps run from white to black at 60 grey
levels in every figure. Text is set in Source Sans, formulas in New Computer Modern, both stored as outlines.
All figures have an opaque white background, so they look the same in the light and dark mode of GitHub.

The GIFs use one palette per scene without dithering; the mean colour error is 0.5 to 1.2 of 255 levels. The MP4
files have the full colour range.

## Earlier versions

The first versions are in [docs/assets/v1](assets/v1), their scripts in `scripts/figures_v1/`. The animated
overview was dropped, because the method animation now shows the same diagram step by step.

| first version | current |
|---|---|
| <img src="assets/v1/demo.gif" width="420" alt="first demo"> | <img src="assets/demo.gif" width="420" alt="current demo"> |
| <img src="assets/v1/overview.png" width="420" alt="first overview"> | <img src="assets/overview.svg" width="420" alt="current overview"> |
| <img src="assets/v1/method.gif" width="420" alt="first method animation"> | <img src="assets/method.gif" width="420" alt="current method animation"> |
| <img src="assets/v1/results.png" width="420" alt="first results"> | <img src="assets/results.svg" width="420" alt="current results"> |
| <img src="assets/v1/selection.png" width="420" alt="first selection"> | <img src="assets/selection.svg" width="420" alt="current selection"> |
| <img src="assets/v1/failures.png" width="420" alt="first failures"> | <img src="assets/failures.svg" width="420" alt="current failures"> |
| <img src="assets/v1/hue_sweep.gif" width="420" alt="first hue sweep"> | <img src="assets/hue_sweep.gif" width="420" alt="current hue sweep"> |
| <img src="assets/v1/training.gif" width="420" alt="first training"> | <img src="assets/training.gif" width="420" alt="current training"> |
