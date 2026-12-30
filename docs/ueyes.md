# UEyes: gaze data, maps, and split

UEyes (Jiang et al., CHI 2023, https://doi.org/10.5281/zenodo.8010312, CC BY 4.0) contains 1,980 screenshots, the fixation logs of 62 viewers, and saliency maps for the first 1 s, 3 s, and 7 s. This repository computes its maps from the logs. The published maps show the gaze at the end of each fixation, when the eye is often already on its way to the next target. The recorded positions also lie above the content that the viewers looked at, by 53 screen pixels on average. This repository corrects this offset.

We reported both problems and the copies in the official split (see [Split](#split)) to the authors in [issue 2](https://github.com/YueJiang-nj/UEyes-CHI2023/issues/2) of their repository. The report contains a short script that shows both problems without the code of this repository.

## Published maps

Each row of a log describes one fixation. The columns `FPOGX` and `FPOGY` hold the position of the fixation, as determined by the fixation filter of the eye tracker. The columns `BPOGX` and `BPOGY` hold one gaze sample, averaged over both eyes (Gazepoint Open Gaze API 2.0, Sections 5.4 and 5.7).

The published fixation maps and heatmaps use `BPOGX` and `BPOGY`. The [code of the authors](https://github.com/YueJiang-nj/UEyes-CHI2023/blob/7bc064175310284c74e64e0c3c2ef264bfbe66e2/data_processing/generate_heatmaps.py) reads these columns, and maps computed from them match the published maps (see [Agreement between viewers](#agreement-between-viewers)).

The sample was recorded at the end of the fixation. Its median distance to the fixation is 132 screen pixels, or about 3.6 degrees of visual angle. The blur of the heatmaps has a standard deviation of 40 pixels. In 64 % of the cases, the sample is closer to the next fixation than to its own.

## Offset of the recorded positions

The recorded positions lie above the content that the viewers looked at. We measured this offset with the edges in the screenshots, because people look at content such as text, icons, and faces. For each viewer, we moved all fixations by the same shift and searched for the shift with the highest edge contrast at the fixations. The search covers 160 screen pixels in each direction in steps of 8 pixels. It uses the 1,642 training images. The table describes the shifts of the 62 viewers in screen pixels.

| Direction | Mean | SD | Range | r between two halves of the images | r with the shift to the other viewers |
| --- | --- | --- | --- | --- | --- |
| down | 53 | 25 | -8 to 120 | 0.86 | 0.91 |
| to the right | 2 | 18 | -40 to 40 | 0.53 | 0.69 |

On average, the fixations have to move down by 53 pixels, or about 1.4 degrees of visual angle. Four checks support this result:

1. A second estimate uses no image content. It searches for the shift that moves the fixations of a viewer to the fixations of the other viewers on the same screenshots. This shift is relative to the other viewers. Across viewers, it correlates with the shift from the edges (last column of the table).
2. On screenshots with the full height of the screen, 9 % of the recorded fixations lie above the screen and 0.2 % lie below it. After the correction, 4.4 % lie above and 0.3 % below.
3. The correction increases the agreement between viewers on images that did not contribute to the estimate (see [Agreement between viewers](#agreement-between-viewers)).
4. The original models m9 and m30 were trained on other data. On the validation images, both fit the recorded positions best after their maps move up by 48 pixels (95 % interval 48 to 56). After the correction, the best shift is 8 pixels up. Its interval ranges from 8 pixels up to 8 pixels down for m9 at 7 s, and from 16 to 0 pixels up for the 3 s map of m30 at 3 s.

The differences between viewers point to the calibration of the eye tracker as the source. After the calibration, each viewer looked at the corners of three grid images ([Jiang et al., 2024](https://arxiv.org/abs/2402.05202), Section 3). The logs of these grids could confirm the source, but the dataset does not contain them. The published maps contain the offset as well.

We correct the offset with one constant shift per viewer, which is stored in `offsets/ueyes.csv`. [Vadillo et al. (2015)](https://doi.org/10.3758/s13428-014-0544-1) also correct eye tracking data afterwards: they fit a linear transformation that moves the fixations to the closest stimuli. A constant shift cannot add information about a single screenshot to the maps. After the correction, the edges show no remaining vertical offset in the lower 80 % of the screenshots. In the upper 20 %, the fixations are still 24 to 32 pixels too high. The blur of the maps has a standard deviation of 40 pixels.

Fixations that start in the first second are still 16 pixels too high, and later fixations show no remaining offset. The maps for 1 s are therefore slightly too high. On the validation images, they fit m9 best after its map moves up by 32 pixels (24 to 40), and the 3 s map of m30 after 24 pixels (16 to 24). Viewers may also look at the top of a screenshot first, which these two maps do not predict.

## Agreement between viewers

The fixation positions and the correction of the offset both increase the agreement between viewers. We split the viewers of a screenshot into two halves and correlated the maps of both halves. The agreement is the mean over all possible splits, or over 1,000 random splits for more than 12 viewers. The table shows means with 95 % bootstrap intervals over 250 of the 291 validation and test images. The other 41 images had fewer than six viewers. None of these images contributed to the estimate of the offsets. Each row changes one more thing than the row above. The last row also contains the fixations that started on the previous screenshot, and it assigns fixations to the durations by their end.

| Duration | Maps | Points on a published disc | CC with the published heatmap | Agreement between viewers (CC) | Difference to the row above |
| --- | --- | --- | --- | --- | --- |
| 1 s | this repository | 1.5 % | 0.512 | 0.461 [0.437, 0.484] |  |
| 1 s | without the correction of the offset | 1.3 % | 0.558 | 0.428 [0.404, 0.453] | -0.033 [-0.043, -0.025] |
| 1 s | also with the gaze sample as position | 70.9 % | 0.847 | 0.378 [0.357, 0.400] | -0.050 [-0.066, -0.034] |
| 1 s | published | 100.0 % | 0.999 | 0.309 [0.290, 0.329] | -0.069 [-0.082, -0.057] |
| 3 s | this repository | 2.7 % | 0.679 | 0.638 [0.618, 0.656] |  |
| 3 s | without the correction of the offset | 3.0 % | 0.755 | 0.610 [0.590, 0.630] | -0.028 [-0.036, -0.022] |
| 3 s | also with the gaze sample as position | 88.3 % | 0.974 | 0.516 [0.496, 0.535] | -0.094 [-0.103, -0.085] |
| 3 s | published | 100.0 % | 0.999 | 0.507 [0.487, 0.527] | -0.009 [-0.012, -0.005] |
| 7 s | this repository | 4.5 % | 0.731 | 0.671 [0.653, 0.688] |  |
| 7 s | without the correction of the offset | 5.2 % | 0.818 | 0.654 [0.637, 0.671] | -0.017 [-0.021, -0.012] |
| 7 s | also with the gaze sample as position | 100.0 % | 0.996 | 0.567 [0.548, 0.586] | -0.087 [-0.094, -0.080] |
| 7 s | published | 100.0 % | 0.999 | 0.570 [0.550, 0.588] | 0.002 [0.001, 0.003] |

## Fixations that started on the previous screenshot

The logs start each screenshot with the fixation that was active when it appeared. Of the first fixations, 89 % have an onset below 0.02 s. Their median distance to the last fixation on the previous screenshot is 34 pixels. The median distance between successive fixations on the same screenshot is 178 pixels. These first fixations therefore reflect the previous screenshot.

## Rules in this repository

1. The position of a fixation is `FPOGX` and `FPOGY`.
2. Each fixation is moved by the shift of its viewer in `offsets/ueyes.csv`.
3. Fixations with an onset below 0.02 s are dropped.
4. A map for 1 s, 3 s, or 7 s contains the fixations that start within this time. Each fixation counts with its viewing time within this window.
5. Fixations outside the screenshot are dropped. The study showed each screenshot centered and scaled to fit 1920 x 1200 pixels.
6. The blur has a standard deviation of 40 screen pixels, as in the published heatmaps. This is about one degree of visual angle.

`Gaze(root, offsets)` in `src/uim_models/ueyes.py` applies these rules. Without `offsets`, it skips the second rule. `Gaze(root, published=True)` reproduces the published maps. `scripts/evaluate.py --maps` selects between these versions (`corrected`, `recorded`, and `published`). Scores against different versions are not comparable.

## Split

The official split has 1,872 training and 108 test images. `splits/ueyes.csv` keeps all test images. UEyes contains posters in up to eight color variants, and the official split separates them: 45 training posters show the design of a test poster in other colors. One more poster and one desktop screenshot share only their layout with a test image. `splits/ueyes.csv` marks these 47 images as `dropped`. About 10 % of the other training images form the validation set, with all copies of an image on the same side.

Near-copies are screenshots whose edge maps correlate at 0.75 or higher. Edge maps ignore the background color. We checked random pairs around this threshold and all dropped images by eye. UEyes does not record the source of a screenshot. Different pages of one website, or different screens of one app or game, can therefore still be on both sides.

## Baselines

Both baselines ignore the content of the screenshot. The table shows means over the 108 test images with 95 % bootstrap intervals.

<!-- table: measures category_mean center_bias -->

| Duration | Map | CC | KLD | NSS | SIM | AUC-Judd | sAUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 s | mean map of the category | 0.438 [0.409, 0.467] | 1.318 [1.235, 1.401] | 1.399 [1.318, 1.487] | 0.371 [0.353, 0.391] | 0.847 [0.836, 0.857] | 0.532 [0.510, 0.554] |
| 1 s | centered Gaussian | 0.121 [0.094, 0.148] | 2.008 [1.939, 2.074] | 0.391 [0.301, 0.478] | 0.212 [0.201, 0.223] | 0.638 [0.612, 0.662] | 0.493 [0.464, 0.521] |
| 3 s | mean map of the category | 0.421 [0.386, 0.457] | 1.115 [1.044, 1.188] | 1.045 [0.960, 1.133] | 0.420 [0.402, 0.439] | 0.779 [0.762, 0.794] | 0.526 [0.503, 0.549] |
| 3 s | centered Gaussian | 0.133 [0.100, 0.167] | 1.541 [1.479, 1.603] | 0.360 [0.284, 0.439] | 0.302 [0.290, 0.316] | 0.612 [0.590, 0.635] | 0.497 [0.473, 0.523] |
| 7 s | mean map of the category | 0.396 [0.364, 0.428] | 0.896 [0.840, 0.954] | 0.778 [0.718, 0.840] | 0.478 [0.461, 0.496] | 0.719 [0.705, 0.734] | 0.524 [0.506, 0.543] |
| 7 s | centered Gaussian | 0.220 [0.186, 0.253] | 1.096 [1.042, 1.154] | 0.436 [0.374, 0.502] | 0.410 [0.395, 0.425] | 0.630 [0.612, 0.649] | 0.501 [0.481, 0.522] |

## Largest possible CC

The test images come from blocks 53, 54, and 55, which up to nine, four, and eight viewers saw. Their maps therefore contain noise, and even a model that predicts the map of infinitely many viewers cannot reach a CC of 1. The noise ceiling estimates the CC of such a model. `scripts/evaluate.py` correlates the maps of two halves of the viewers of each image, as described in [Agreement between viewers](#agreement-between-viewers). `scripts/compare.py` averages this agreement over images and applies the Spearman-Brown formula. On the test images, the noise ceiling is 0.756 [0.730, 0.778] at 1 s, 0.843 [0.826, 0.859] at 3 s, and 0.865 [0.851, 0.877] at 7 s.

We checked the estimate on 36 screenshots with at least 22 viewers. We drew four, eight, or nine viewers and compared their predicted ceiling with the measured CC against the remaining viewers. The measured CC is corrected for the noise of the remaining viewers. The predicted ceiling is 0.005 to 0.018 higher than the measured CC in all nine rows. The noise ceiling of the test images is therefore probably slightly too high as well.

| Duration | Viewers | Predicted | Measured |
| --- | --- | --- | --- |
| 1 s | 4 | 0.652 | 0.637 |
| 1 s | 8 | 0.756 | 0.750 |
| 1 s | 9 | 0.775 | 0.770 |
| 3 s | 4 | 0.774 | 0.761 |
| 3 s | 8 | 0.859 | 0.849 |
| 3 s | 9 | 0.873 | 0.861 |
| 7 s | 4 | 0.792 | 0.774 |
| 7 s | 8 | 0.868 | 0.856 |
| 7 s | 9 | 0.880 | 0.870 |

## Reproduce the numbers

```
uv run --no-sync python scripts/estimate_offsets.py
uv run --no-sync python scripts/predict_uim.py --subset val
uv run --no-sync python scripts/check_offsets.py m9=runs/uim/m9/val
uv run --no-sync python scripts/check_offsets.py m30=runs/uim/m30_3s/val --duration 3
uv run --no-sync python scripts/check_offsets.py m9=runs/uim/m9/val m30=runs/uim/m30_3s/val --duration 1
uv run --no-sync python scripts/compare_ueyes_maps.py
uv run --no-sync python scripts/evaluate.py
uv run --no-sync python scripts/compare.py results/scores.csv
uv run --no-sync python scripts/check_noise_ceiling.py
```
