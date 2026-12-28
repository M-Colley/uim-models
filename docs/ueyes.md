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
| 1 s | this repository, gaze sample as position | 69.7 % | 0.841 | 0.395 [0.374, 0.417] | -0.040 [-0.053, -0.026] |
| 1 s | published | 100.0 % | 0.999 | 0.321 [0.302, 0.341] | -0.114 [-0.130, -0.098] |
| 3 s | this repository | 3.1 % | 0.780 | 0.614 [0.594, 0.633] |  |
| 3 s | this repository, gaze sample as position | 88.7 % | 0.976 | 0.529 [0.509, 0.548] | -0.085 [-0.094, -0.075] |
| 3 s | published | 100.0 % | 0.999 | 0.522 [0.502, 0.541] | -0.092 [-0.102, -0.082] |
| 7 s | this repository | 5.5 % | 0.825 | 0.652 [0.634, 0.670] |  |
| 7 s | this repository, gaze sample as position | 100.0 % | 0.996 | 0.571 [0.552, 0.589] | -0.082 [-0.088, -0.075] |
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

Both baselines ignore the content of the screenshot. The table shows means over the 108 test images with 95 % bootstrap intervals.

| Duration | Baseline | CC | KLD | NSS | SIM | AUC-Judd | sAUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 s | mean map of the category | 0.454 [0.426, 0.484] | 1.304 [1.221, 1.386] | 1.479 [1.395, 1.572] | 0.374 [0.355, 0.393] | 0.856 [0.846, 0.866] | 0.527 [0.506, 0.550] |
| 1 s | centered Gaussian | 0.081 [0.053, 0.108] | 2.084 [2.014, 2.154] | 0.256 [0.166, 0.346] | 0.200 [0.190, 0.210] | 0.602 [0.577, 0.627] | 0.489 [0.461, 0.517] |
| 3 s | mean map of the category | 0.442 [0.408, 0.476] | 1.098 [1.032, 1.168] | 1.127 [1.042, 1.217] | 0.422 [0.405, 0.441] | 0.794 [0.779, 0.809] | 0.527 [0.504, 0.550] |
| 3 s | centered Gaussian | 0.100 [0.066, 0.136] | 1.610 [1.545, 1.676] | 0.275 [0.193, 0.359] | 0.288 [0.275, 0.301] | 0.588 [0.564, 0.613] | 0.495 [0.470, 0.522] |
| 7 s | mean map of the category | 0.418 [0.387, 0.448] | 0.887 [0.831, 0.944] | 0.838 [0.778, 0.898] | 0.479 [0.463, 0.497] | 0.735 [0.721, 0.749] | 0.524 [0.505, 0.542] |
| 7 s | centered Gaussian | 0.197 [0.162, 0.231] | 1.143 [1.087, 1.203] | 0.394 [0.328, 0.461] | 0.397 [0.382, 0.413] | 0.619 [0.599, 0.638] | 0.500 [0.478, 0.522] |

## Largest possible CC

The test images come from blocks 53, 54, and 55, which nine, four, and eight viewers saw. Their maps therefore contain noise, and even a model that predicts the map of infinitely many viewers cannot reach a CC of 1. `scripts/evaluate.py` estimates the CC of such a model as the noise ceiling. It correlates the maps of two random halves of the viewers, averages this agreement over images, and applies the Spearman-Brown formula. On the test images, the noise ceiling is 0.734 [0.704, 0.762] at 1 s, 0.837 [0.819, 0.853] at 3 s, and 0.862 [0.849, 0.875] at 7 s.

We checked the estimate on 36 screenshots with at least 22 viewers. We drew four, eight, or nine viewers and compared their predicted ceiling with the measured CC against the remaining viewers. The measured CC is corrected for the noise of the remaining viewers.

| Duration | Viewers | Predicted | Measured |
| --- | --- | --- | --- |
| 1 s | 4 | 0.637 | 0.627 |
| 1 s | 8 | 0.744 | 0.743 |
| 1 s | 9 | 0.761 | 0.763 |
| 3 s | 4 | 0.760 | 0.751 |
| 3 s | 8 | 0.847 | 0.844 |
| 3 s | 9 | 0.862 | 0.853 |
| 7 s | 4 | 0.782 | 0.765 |
| 7 s | 8 | 0.858 | 0.849 |
| 7 s | 9 | 0.871 | 0.860 |

## Reproduce the numbers

```
uv run --no-sync python scripts/compare_ueyes_maps.py
uv run --no-sync python scripts/evaluate.py
uv run --no-sync python scripts/check_noise_ceiling.py
```
