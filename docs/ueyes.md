# UEyes: gaze data, maps, and split

UEyes (Jiang et al., CHI 2023, https://doi.org/10.5281/zenodo.8010312, CC BY 4.0) contains 1,980 screenshots, the fixation logs of 62 viewers, and saliency maps for the first 1 s, 3 s, and 7 s. This repository computes its maps from the logs. The published maps show the gaze at the end of each fixation, when the eye is often already on its way to the next target.

## Published maps

Each row of a log describes one fixation. The columns `FPOGX` and `FPOGY` hold the position of the fixation, as determined by the fixation filter of the eye tracker. The columns `BPOGX` and `BPOGY` hold one gaze sample, averaged over both eyes (Gazepoint Open Gaze API 2.0, Sections 5.4 and 5.7).

The published fixation maps and heatmaps use `BPOGX` and `BPOGY`. The [code of the authors](https://github.com/YueJiang-nj/UEyes-CHI2023/blob/7bc064175310284c74e64e0c3c2ef264bfbe66e2/data_processing/generate_heatmaps.py) reads these columns, and maps computed from them match the published maps (see the table).

The sample was recorded at the end of the fixation. Its median distance to the fixation is 132 screen pixels, or about 3.6 degrees of visual angle. The blur of the heatmaps has a standard deviation of 40 pixels. In 64 % of the cases, the sample is closer to the next fixation than to its own.

Maps with the fixation positions increase the agreement between viewers. We split the viewers of a screenshot into random halves and correlated the maps of both halves (10 splits each). The table shows means with 95 % bootstrap intervals over 285 of 300 random screenshots. The other 15 had fewer than six viewers. The second row of each duration changes only the position.

| Duration | Maps | Points on a published disc | CC with the published heatmap | Agreement between viewers (CC) | Difference to this repository |
| --- | --- | --- | --- | --- | --- |
| 1 s | this repository | 1.2 % | 0.569 | 0.435 [0.412, 0.458] |  |
| 1 s | this repository, gaze sample as position | 69.7 % | 0.841 | 0.396 [0.374, 0.417] | -0.039 [-0.053, -0.025] |
| 1 s | published | 100.0 % | 0.999 | 0.321 [0.302, 0.341] | -0.114 [-0.130, -0.098] |
| 3 s | this repository | 3.1 % | 0.780 | 0.614 [0.594, 0.633] |  |
| 3 s | this repository, gaze sample as position | 88.7 % | 0.976 | 0.529 [0.509, 0.548] | -0.085 [-0.094, -0.075] |
| 3 s | published | 100.0 % | 0.999 | 0.522 [0.502, 0.541] | -0.092 [-0.102, -0.082] |
| 7 s | this repository | 5.5 % | 0.825 | 0.652 [0.634, 0.670] |  |
| 7 s | this repository, gaze sample as position | 100.0 % | 0.996 | 0.571 [0.552, 0.589] | -0.081 [-0.088, -0.075] |
| 7 s | published | 100.0 % | 0.999 | 0.573 [0.554, 0.592] | -0.079 [-0.085, -0.072] |

## Fixations that started on the previous screenshot

The logs start each screenshot with the fixation that was active when it appeared. Of the first fixations, 89 % have an onset below 0.02 s. Their median distance to the last fixation on the previous screenshot is 34 pixels. The median distance between successive fixations on the same screenshot is 178 pixels. These first fixations therefore reflect the previous screenshot.

## Rules in this repository

1. The position of a fixation is `FPOGX` and `FPOGY`.
2. Fixations with an onset below 0.02 s are dropped.
3. A map for 1 s, 3 s, or 7 s contains the fixations that start within this time. Each fixation counts with its viewing time within this window.
4. Fixations outside the screenshot are dropped. The study showed each screenshot centered and scaled to fit 1920 x 1200 pixels.
5. The blur has a standard deviation of 40 screen pixels, as in the published heatmaps. This is about one degree of visual angle.

`Gaze(root, published=True)` in `src/uim_models/ueyes.py` reproduces the published maps. `scripts/evaluate.py --published` evaluates predictions against them. Scores against the two versions are not comparable.

## Split

The official split has 1,872 training and 108 test images. `splits/ueyes.csv` keeps all test images. UEyes contains posters in up to eight background colors, and the official split separates such copies: 46 training posters and 1 desktop screenshot are near-copies of test images. `splits/ueyes.csv` marks them as `dropped`. About 10 % of the other training images form the validation set, with all copies of an image on the same side.

Near-copies are screenshots whose edge maps correlate at 0.75 or higher. Edge maps ignore the background color. We checked random pairs around this threshold by eye. UEyes does not record the source websites, so two different pages of one website can still be on both sides.

## Baselines

Both baselines ignore the content of the screenshot. The table shows means over the 108 test images with 95 % bootstrap intervals. The agreement between viewers limits the possible CC. By the Spearman-Brown formula, a model that predicts the map of infinitely many viewers would reach about 0.78 at 1 s, 0.87 at 3 s, and 0.89 at 7 s.

| Duration | Baseline | CC | KLD | NSS | SIM | AUC-Judd | sAUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 s | mean map of the category | 0.454 [0.426, 0.484] | 1.304 [1.220, 1.386] | 1.479 [1.395, 1.572] | 0.374 [0.356, 0.393] | 0.856 [0.846, 0.866] | 0.527 [0.506, 0.550] |
| 1 s | centered Gaussian | 0.083 [0.056, 0.110] | 2.082 [2.013, 2.152] | 0.262 [0.172, 0.352] | 0.200 [0.190, 0.211] | 0.604 [0.579, 0.629] | 0.488 [0.460, 0.516] |
| 3 s | mean map of the category | 0.442 [0.408, 0.475] | 1.098 [1.032, 1.168] | 1.126 [1.041, 1.216] | 0.422 [0.405, 0.441] | 0.794 [0.778, 0.809] | 0.527 [0.504, 0.551] |
| 3 s | centered Gaussian | 0.103 [0.068, 0.138] | 1.609 [1.544, 1.674] | 0.279 [0.198, 0.363] | 0.288 [0.276, 0.302] | 0.589 [0.566, 0.614] | 0.495 [0.469, 0.522] |
| 7 s | mean map of the category | 0.418 [0.387, 0.448] | 0.887 [0.831, 0.944] | 0.838 [0.778, 0.899] | 0.479 [0.463, 0.497] | 0.735 [0.720, 0.748] | 0.524 [0.505, 0.543] |
| 7 s | centered Gaussian | 0.200 [0.165, 0.233] | 1.142 [1.086, 1.202] | 0.398 [0.332, 0.464] | 0.398 [0.383, 0.413] | 0.619 [0.600, 0.639] | 0.499 [0.478, 0.521] |

## Reproduce the numbers

```
uv run python scripts/compare_ueyes_maps.py
uv run python scripts/evaluate.py
```
