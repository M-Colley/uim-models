# umsi_dinov2: gaze on a user interface within 7 s

`umsi_dinov2` predicts where people look on a screenshot during the first 7 s. It is a candidate to replace metric m9 of User Interface Metrics (UIM), because the terms of m9 exclude commercial use.

**Status:** research only, weights unpublished. The rights in the UEyes screenshots need a legal check before a release.

## Model

| Property | Value |
| --- | --- |
| Architecture | Unified Model of Saliency and Importance (UMSI), implemented from the paper by Fosco et al. (UIST 2020, arXiv 2008.02912) |
| Encoder | DINOv2 ViT-S/14 with registers, frozen, 22.1 million parameters, Apache-2.0 |
| Trained part | atrous pyramid, classification branch, and decoder, 8.0 million parameters |
| Input | RGB screenshot, scaled to fit 518 x 518 pixels and padded |
| Output | density over the pixels of the screenshot |
| Training | 10 epochs, batch size 8, learning rate 0.0003, seeds 1, 2, and 3 |

`src/uim_models/models.py` lists the deviations from the paper. `docs/training.md` describes how the settings were chosen.

## Training data

UEyes (Jiang et al., CHI 2023, https://doi.org/10.5281/zenodo.8010312, CC BY 4.0) contains webpages, desktop interfaces, mobile interfaces, and posters. The model was trained on 1,642 screenshots, and 183 other screenshots determined its settings. The target maps are computed from the fixation logs after a correction of the gaze positions. `docs/ueyes.md` describes the correction, the maps, and the split.

## Results

`umsi_dinov2` predicts the gaze better than m9. Its correlation coefficient (CC) with the measured map is higher by 0.293. m9 was trained on other data, so we also adapted its map to UEyes with a blur, a power function, and the mean map of the category (`scripts/adapt_maps.py`). `umsi_dinov2` exceeds the CC of the adapted map by 0.222. The mean map of the category ignores the content of the screenshot, and `umsi_dinov2` exceeds its CC by 0.344. The model reaches 86 % of the noise ceiling, which is the expected CC of a perfect model. The disagreement between viewers limits this value. With a ResNet-50 encoder (`umsi_resnet50`), the CC is lower by 0.093. At 7 s, we found no statistically significant difference to `mdsem_dinov2`. The difference in CC (UMSI minus MD-SEM) is 0.001 [-0.008, 0.010].

The table shows means over the 108 test images of UEyes with 95 % bootstrap intervals over images. The scores of an image are averaged over the three seeds. The mean map of the category and the centered Gaussian ignore the content of the screenshot. The other measures are the Kullback-Leibler divergence (KLD), the normalized scanpath saliency (NSS), the similarity (SIM), and two variants of the area under the curve (AUC). AUC-Judd compares the fixated pixels with all other pixels of the image. Shuffled AUC (sAUC) compares them with the fixations on other images. A lower KLD is better. For all other measures, a higher value is better.

<!-- table: measures umsi_dinov2 m9 m9_adapted umsi_resnet50 category_mean center_bias noise_ceiling -->

| Duration | Map | CC | KLD | NSS | SIM | AUC-Judd | sAUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 7 s | `umsi_dinov2` | 0.740 [0.716, 0.761] | 0.409 [0.378, 0.445] | 1.529 [1.448, 1.626] | 0.668 [0.653, 0.682] | 0.831 [0.821, 0.840] | 0.748 [0.735, 0.761] |
| 7 s | m9 | 0.447 [0.418, 0.474] | 1.156 [1.050, 1.313] | 0.910 [0.836, 0.998] | 0.516 [0.502, 0.529] | 0.739 [0.725, 0.752] | 0.638 [0.622, 0.653] |
| 7 s | m9, adapted | 0.518 [0.485, 0.549] | 0.755 [0.709, 0.803] | 1.053 [0.974, 1.148] | 0.527 [0.513, 0.543] | 0.760 [0.747, 0.773] | 0.613 [0.596, 0.631] |
| 7 s | `umsi_resnet50` | 0.647 [0.618, 0.674] | 0.533 [0.494, 0.576] | 1.330 [1.247, 1.432] | 0.611 [0.595, 0.627] | 0.809 [0.798, 0.820] | 0.715 [0.700, 0.729] |
| 7 s | mean map of the category | 0.396 [0.364, 0.428] | 0.896 [0.840, 0.954] | 0.778 [0.718, 0.840] | 0.478 [0.461, 0.496] | 0.719 [0.705, 0.734] | 0.524 [0.506, 0.543] |
| 7 s | centered Gaussian | 0.220 [0.186, 0.253] | 1.096 [1.042, 1.154] | 0.436 [0.374, 0.502] | 0.410 [0.395, 0.425] | 0.630 [0.612, 0.649] | 0.501 [0.481, 0.522] |
| 7 s | noise ceiling | 0.865 [0.851, 0.877] |  |  |  |  |  |

The next table shows the paired differences to the other maps.

<!-- table: measures umsi_dinov2:category_mean umsi_dinov2:m9 umsi_dinov2:m9_adapted umsi_dinov2:umsi_resnet50 -->

| Duration | Map | CC | KLD | NSS | SIM | AUC-Judd | sAUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 7 s | `umsi_dinov2` minus mean map of the category | 0.344 [0.311, 0.376] | -0.487 [-0.538, -0.438] | 0.751 [0.674, 0.838] | 0.190 [0.173, 0.209] | 0.112 [0.099, 0.125] | 0.224 [0.205, 0.245] |
| 7 s | `umsi_dinov2` minus m9 | 0.293 [0.266, 0.320] | -0.747 [-0.904, -0.641] | 0.619 [0.562, 0.682] | 0.152 [0.138, 0.165] | 0.092 [0.083, 0.102] | 0.111 [0.098, 0.125] |
| 7 s | `umsi_dinov2` minus m9, adapted | 0.222 [0.193, 0.252] | -0.346 [-0.385, -0.310] | 0.477 [0.417, 0.542] | 0.141 [0.127, 0.154] | 0.071 [0.062, 0.081] | 0.135 [0.120, 0.151] |
| 7 s | `umsi_dinov2` minus `umsi_resnet50` | 0.093 [0.077, 0.111] | -0.123 [-0.147, -0.103] | 0.199 [0.166, 0.241] | 0.057 [0.049, 0.066] | 0.022 [0.018, 0.026] | 0.033 [0.027, 0.040] |

The next table shows the CC in each category. Each category has 27 test images.

<!-- table: categories umsi_dinov2 m9 m9_adapted category_mean noise_ceiling -->

| Duration | Category | `umsi_dinov2` | m9 | m9, adapted | mean map of the category | noise ceiling |
| --- | --- | --- | --- | --- | --- | --- |
| 7 s | desktop | 0.703 [0.654, 0.739] | 0.428 [0.365, 0.491] | 0.468 [0.398, 0.537] | 0.312 [0.253, 0.366] | 0.849 [0.824, 0.869] |
| 7 s | mobile | 0.827 [0.795, 0.852] | 0.503 [0.441, 0.552] | 0.592 [0.532, 0.646] | 0.473 [0.413, 0.526] | 0.903 [0.882, 0.920] |
| 7 s | poster | 0.758 [0.711, 0.794] | 0.441 [0.387, 0.493] | 0.533 [0.469, 0.595] | 0.412 [0.333, 0.485] | 0.868 [0.838, 0.890] |
| 7 s | web | 0.672 [0.630, 0.711] | 0.416 [0.368, 0.462] | 0.480 [0.426, 0.532] | 0.387 [0.338, 0.436] | 0.833 [0.803, 0.860] |

## Limits

- All 18 viewers of the test images also viewed training images. The scores and their intervals describe new screenshots for known viewers. They do not contain the uncertainty from the choice of viewers.
- Only `umsi_dinov2` and `umsi_resnet50` were trained on gaze data from these viewers. m9 was trained on other data to predict which elements people mark as important. It may have been trained on some of the test images, because UEyes takes webpages and posters from Imp1k. Its map is exactly zero for 15 % of the cells on average, which raises its KLD.
- All gaze data come from one study.
- The recorded gaze positions were too high. A constant shift for each viewer corrects them. In the upper 20 % of the screenshots, the corrected positions are still 24 to 32 screen pixels too high.
- The test images were scored in two rounds, because the first round revealed the wrong positions. `docs/training.md` describes both rounds.
- UEyes covers four categories. Other interfaces were not tested.
- The map shows the expected gaze of a group. Single persons can look elsewhere.

## Reproduce

The tables are computed from `scores/ueyes_test.csv`. `uv run --no-sync python scripts/write_tables.py --check` recomputes them. The commands below train the model and score it.

```
uv sync --extra cu132 --group dev
uv run --no-sync python scripts/download.py manifests/datasets.toml
uv run --no-sync python scripts/train.py --config configs/umsi_dinov2.toml
uv run --no-sync python scripts/predict.py \
    runs/umsi_dinov2-lr0.0003-seed1 \
    runs/umsi_dinov2-lr0.0003-seed2 \
    runs/umsi_dinov2-lr0.0003-seed3
uv run --no-sync python scripts/evaluate.py \
    umsi_dinov2=runs/umsi_dinov2-lr0.0003-seed1/predictions/test \
    umsi_dinov2=runs/umsi_dinov2-lr0.0003-seed2/predictions/test \
    umsi_dinov2=runs/umsi_dinov2-lr0.0003-seed3/predictions/test
uv run --no-sync python scripts/compare.py results/scores.csv
```
