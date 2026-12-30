# Sample size

Status: estimated from the UEyes eye tracking data. The pilot replaces the estimate.

## Recommendation

- 22, 44, and 66 valid gaze points per image at 1 s, 3 s, and 7 s.
- 28 submitted sessions per list at an exclusion rate of 20 %.
- 900 images (225 per category), 90 images per session, and 60 lists, so 1,680 sessions.
- H1 can fail at 7 s. The criterion is 0.80, and the two estimates for 66 points are 0.67 and 0.82. The pilot shows which estimate fits.

## Values in the sources

| Source | Value | Location |
| --- | --- | --- |
| Rudoy et al. | about 50 gaze locations per frame | experimental validation |
| Newman et al. (TurkEyes) | one point per participant and image; cost estimate based on 50 participants | CodeCharts section |
| Fosco et al. | 50 points per image and duration, 44 valid on average, 1,000 images | Section 3 |
| Fosco et al. | split-half CC 0.76 (0.5 s), 0.68 (3 s), 0.67 (5 s), 10 splits | Section 4.1 |
| Fosco et al. | about 12 % of data discarded; 18 to 22 points per group in a supplement analysis | supplement, Sections 1 and 2.1 |
| Jiang et al. (UEyes) | 62 retained participants, 1,980 images, 495 per category | Sections 3 and 3.1 |
| Jiang et al. (UEyes) | 3 to 24 viewers per image, median 9 | eye tracker logs |

## Estimate from UEyes

`uv run --no-project sample_size.py PATH` (about 10 s), where `PATH` is the `UEyes_dataset` directory. The script uses the fixation positions of 400 random images. The recorded positions lie above the content that the viewers looked at, so the script moves the fixations of each viewer by the shift in `offsets/ueyes.csv`. The maps have the display size and the blur of this study. The viewers of an image are split into halves (20 splits), and each half gives 10 points. The Spearman-Brown formula extrapolates the reliability of each image to more points. The table shows means over images.

A CodeCharts point shows where a participant looks when the image disappears. UEyes offers two substitutes. The first uses all fixations within the duration. In the test of Fosco et al. (2020, Section 3), all fixations fit CodeCharts slightly better than the last fixation (CC 0.57 against 0.54). The second uses the fixations of the last second. Gaze positions differ more between viewers after several seconds, so this estimate is lower at 7 s.

| Duration | Fixations | 22 | 30 | 44 | 66 | 100 | Points for 0.80 | Images |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 s | all | 0.82 | 0.86 | 0.89 | 0.93 | 0.95 | 20 | 277 |
| 1 s | last second | 0.82 | 0.86 | 0.89 | 0.93 | 0.95 | 20 | 277 |
| 3 s | all | 0.76 | 0.81 | 0.86 | 0.90 | 0.93 | 29 | 394 |
| 3 s | last second | 0.69 | 0.74 | 0.80 | 0.85 | 0.89 | 45 | 265 |
| 7 s | all | 0.63 | 0.70 | 0.76 | 0.82 | 0.87 | 56 | 400 |
| 7 s | last second | 0.48 | 0.54 | 0.61 | 0.67 | 0.73 | 175 | 208 |

The split-half CC of 0.68 at 3 s in Fosco et al. (2020) corresponds to a reliability of 0.82 at 44 points. This value lies between the two estimates.

Two properties of the estimate act in opposite directions. Each half has about four viewers with several fixations each. These points are dependent, so independent participants can give higher values. CodeCharts adds errors when participants read and report the code, which lowers the values.

Direct measurements at 7 s confirm the extrapolation. The difference is at most 0.011.

| Points | Extrapolated | Measured | Images |
| --- | --- | --- | --- |
| 30 | 0.695 | 0.695 | 399 |
| 44 | 0.762 | 0.758 | 394 |
| 66 | 0.821 | 0.817 | 389 |
| 100 | 0.872 | 0.861 | 363 |

## Points per duration

Equal numbers of points would give more than H1 needs at 1 s and too little at 7 s. The rotation of 1, 3, 3, 7, 7, and 7 s moves points from 1 s to 7 s. Under the first estimate, 56 points meet the criterion at 7 s. Under the second estimate, 7 s needs about 175 points.

| Valid points at 1 s, 3 s, 7 s | Images | Sessions | Reliability at 1 s | 3 s | 7 s |
| --- | --- | --- | --- | --- | --- |
| 44, 44, 44 | 900 | 1,650 | 0.89 | 0.80 to 0.86 | 0.61 to 0.76 |
| 22, 44, 66 (plan) | 900 | 1,680 | 0.82 | 0.80 to 0.86 | 0.67 to 0.82 |
| 22, 44, 100 | 900 | 2,090 | 0.82 | 0.80 to 0.86 | 0.73 to 0.87 |
| 22, 44, 100 | 700 | 1,626 | 0.82 | 0.80 to 0.86 | 0.73 to 0.87 |

## Differences between durations (H2)

The table shows the correlation within durations minus the correlation between durations for maps with 10 points per half. The detectable difference applies to a two-sided alpha of .0167 (three pairs), a power of .90, and a normal approximation. All observed differences exceed it.

| Pair | Mean difference | SD | Detectable with 900 images | Images |
| --- | --- | --- | --- | --- |
| 1 s and 3 s | 0.064 | 0.065 | 0.008 | 277 |
| 3 s and 7 s | 0.044 | 0.046 | 0.006 | 277 |
| 1 s and 7 s | 0.140 | 0.092 | 0.011 | 277 |

## Exclusion rate

The exclusion rate of 20 % is the 12 % of Fosco et al. plus a margin for the added timing, focus, and invalid-code rules and for unsupervised hardware. The pilot replaces this assumption.

## Number of images

The number of images is a budget decision. No source used here gives the number needed to train a model. CodeCharts1K has 1,000 images and UEyes has 1,980. 900 images give 225 per category. More images with fewer points may train better models and give less reliable evaluation maps. One option is the planned number of points on a test set and fewer on the training set.
