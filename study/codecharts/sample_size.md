# Sample size

Status: preliminary. The reliability values come from a synthetic model because the UEyes fixation maps are not downloaded.

## Recommendation

- 44 valid gaze points per image and duration.
- 55 collected points at an exclusion rate of 20 %.
- 900 images (225 per category).
- 90 images per session, so 1,650 sessions (900 x 3 x 55 / 90), 55 per list.

## Values in the sources

| Source | Value | Location |
| --- | --- | --- |
| Rudoy et al. | about 50 gaze locations per frame | experimental validation |
| Newman et al. (TurkEyes) | one point per participant and image; cost estimate based on 50 participants | CodeCharts section |
| Fosco et al. | 50 points per image and duration, 44 valid on average, 1,000 images | Section 3 |
| Fosco et al. | split-half CC 0.76 (0.5 s), 0.68 (3 s), 0.67 (5 s), 10 splits | Section 4.1 |
| Fosco et al. | about 12 % of data discarded; 18 to 22 points per group in a supplement analysis | supplement, Sections 1 and 2.1 |
| Jiang et al. (UEyes) | 62 retained participants, 1,980 images, 495 per category | Sections 3 and 3.1 |
| Jiang et al. (UEyes) | about 10 observers per image (62 x 9 / 55, derived here) | Section 3.2 |

## Simulation

`uv run --no-project sample_size.py` (about 15 s). Each synthetic image is a mixture of 3 to 8 Gaussian clusters (standard deviation 40 px) and a uniform share. The uniform share is calibrated per duration so that the half-split CC at 20 points matches 0.76, 0.68, and 0.67. The values of 0.5 s and 5 s stand in for 1 s and 7 s. The calibration fixes the level of the curve. The simulation therefore only shows how reliability changes with the number of points under this model. It uses 60 images and 10 splits.

| Points | Corrected reliability 1 s | 3 s | 7 s |
| --- | --- | --- | --- |
| 10 | 0.63 | 0.49 | 0.49 |
| 20 | 0.77 | 0.68 | 0.68 |
| 30 | 0.84 | 0.77 | 0.76 |
| 40 | 0.87 | 0.81 | 0.81 |
| 50 | 0.89 | 0.84 | 0.84 |
| 60 | 0.91 | 0.86 | 0.86 |
| 80 | 0.93 | 0.90 | 0.89 |
| 100 | 0.95 | 0.92 | 0.91 |

The criterion of H1 (0.80) is met from about 40 points. 44 points add a small margin and match CodeCharts1K.

With UEyes data: `uv run --no-project sample_size.py --ueyes PATH`, where `PATH` is the `saliency_maps` directory of UEyes. UEyes pools about 10 observers, and the script draws fixations as independent points. Fixations of one observer are dependent, so the result will be optimistic.

## Number of participants

| Images | Valid points | Collected points | Sessions |
| --- | --- | --- | --- |
| 300 | 30 | 38 | 380 |
| 300 | 44 | 55 | 550 |
| 900 | 30 | 38 | 1,140 |
| 900 | 44 | 55 | 1,650 |
| 900 | 60 | 75 | 2,250 |

The exclusion rate of 20 % is the 12 % of Fosco et al. plus a margin for the added timing, focus, and invalid-code rules and for unsupervised hardware. The pilot replaces this assumption.

## Number of images

The number of images is a budget decision. No source used here gives the number needed to train a model. CodeCharts1K has 1,000 images and UEyes has 1,980. 900 images give 225 per category. More images with fewer points may train better models and give less reliable evaluation maps. One option is 44 valid points on a test set and fewer on the training set.
