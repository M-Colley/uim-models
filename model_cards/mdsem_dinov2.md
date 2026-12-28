# mdsem_dinov2: gaze on a user interface within 1 s, 3 s, and 7 s

`mdsem_dinov2` predicts where people look on a screenshot during the first 1 s, 3 s, and 7 s. It is a candidate to replace metric m30 of User Interface Metrics (UIM), which predicts maps for 0.5 s, 3 s, and 5 s. The checkpoint of m30 has no stated license, and its training images are for research and education only.

**Status:** research only, weights unpublished. The rights in the UEyes screenshots need a legal check before a release.

## Model

| Property | Value |
| --- | --- |
| Architecture | Multi-Duration Saliency Excited Model (MD-SEM), implemented from the paper by Fosco et al. (CVPR 2020) |
| Encoder | DINOv2 ViT-S/14 with registers, frozen, 22.1 million parameters, Apache-2.0 |
| Trained part | temporal module and decoder, 4.5 million parameters |
| Input | RGB screenshot, scaled to fit 518 x 518 pixels and padded |
| Output | one density per duration over the pixels of the screenshot |
| Training | 10 epochs, batch size 8, learning rate 0.0003, NSS weight 1, seeds 1, 2, and 3 |

`src/uim_models/models.py` lists the deviations from the paper. `docs/training.md` describes how the settings were chosen.

## Training data

UEyes (Jiang et al., CHI 2023, https://doi.org/10.5281/zenodo.8010312, CC BY 4.0) contains webpages, desktop interfaces, mobile interfaces, and posters. The model was trained on 1,642 screenshots, and 183 other screenshots determined its settings. The target maps are computed from the fixation logs after a correction of the gaze positions. `docs/ueyes.md` describes the correction, the maps, and the split.

## Results

`mdsem_dinov2` predicts the gaze better than m30 and m9. At 3 s, its correlation coefficient (CC) with the measured map exceeds the CC of the 3 s map of m30 by 0.268. m9 and m30 were trained on other data, so we also adapted their maps to UEyes with a blur, a power function, and the mean map of the category (`scripts/adapt_maps.py`). `mdsem_dinov2` exceeds the CC of both adapted maps by 0.10 at 1 s, by 0.16 and 0.18 at 3 s, and by 0.19 and 0.22 at 7 s. For posters at 1 s, we found no statistically significant difference to the adapted maps. The mean map of the category ignores the content of the screenshot, and `mdsem_dinov2` exceeds its CC by 0.191 at 1 s, 0.312 at 3 s, and 0.342 at 7 s. The model reaches 83 % to 87 % of the noise ceiling, which is the expected CC of a perfect model. The disagreement between viewers limits this value. At 7 s, we found no statistically significant difference to `umsi_dinov2`. The difference in CC (UMSI minus MD-SEM) is 0.001 [-0.008, 0.010].

The table shows means over the 108 test images of UEyes with 95 % bootstrap intervals over images. The scores of an image are averaged over the three seeds. The mean map of the category and the centered Gaussian ignore the content of the screenshot. The other measures are the Kullback-Leibler divergence (KLD), the normalized scanpath saliency (NSS), the similarity (SIM), and two variants of the area under the curve (AUC). AUC-Judd compares the fixated pixels with all other pixels of the image. Shuffled AUC (sAUC) compares them with the fixations on other images. A lower KLD is better. For all other measures, a higher value is better.

<!-- table: measures mdsem_dinov2 m30_3s m30_3s_adapted m9 m9_adapted category_mean center_bias noise_ceiling -->

| Duration | Map | CC | KLD | NSS | SIM | AUC-Judd | sAUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 s | `mdsem_dinov2` | 0.629 [0.595, 0.659] | 0.999 [0.927, 1.080] | 2.243 [2.102, 2.397] | 0.486 [0.465, 0.507] | 0.888 [0.879, 0.895] | 0.696 [0.678, 0.712] |
| 1 s | m30, 3 s map | 0.338 [0.309, 0.368] | 1.650 [1.571, 1.751] | 1.230 [1.114, 1.354] | 0.299 [0.286, 0.314] | 0.795 [0.780, 0.808] | 0.666 [0.650, 0.682] |
| 1 s | m30, 3 s map, adapted | 0.532 [0.503, 0.562] | 1.167 [1.092, 1.243] | 1.806 [1.699, 1.922] | 0.423 [0.405, 0.442] | 0.871 [0.862, 0.879] | 0.637 [0.619, 0.656] |
| 1 s | m9 | 0.335 [0.312, 0.358] | 2.097 [1.909, 2.471] | 1.149 [1.057, 1.243] | 0.303 [0.289, 0.316] | 0.784 [0.768, 0.799] | 0.640 [0.622, 0.658] |
| 1 s | m9, adapted | 0.528 [0.499, 0.557] | 1.208 [1.123, 1.299] | 1.751 [1.647, 1.865] | 0.441 [0.423, 0.460] | 0.868 [0.859, 0.877] | 0.627 [0.608, 0.645] |
| 1 s | mean map of the category | 0.438 [0.409, 0.467] | 1.318 [1.235, 1.401] | 1.399 [1.318, 1.487] | 0.371 [0.353, 0.391] | 0.847 [0.836, 0.857] | 0.532 [0.510, 0.554] |
| 1 s | centered Gaussian | 0.121 [0.094, 0.148] | 2.008 [1.939, 2.074] | 0.391 [0.301, 0.478] | 0.212 [0.201, 0.223] | 0.638 [0.612, 0.662] | 0.493 [0.464, 0.521] |
| 1 s | noise ceiling | 0.756 [0.730, 0.778] |  |  |  |  |  |
| 3 s | `mdsem_dinov2` | 0.733 [0.705, 0.758] | 0.573 [0.528, 0.623] | 1.942 [1.833, 2.057] | 0.610 [0.592, 0.628] | 0.871 [0.863, 0.878] | 0.754 [0.740, 0.767] |
| 3 s | m30, 3 s map | 0.465 [0.434, 0.496] | 1.054 [1.003, 1.108] | 1.224 [1.130, 1.332] | 0.438 [0.422, 0.453] | 0.798 [0.785, 0.810] | 0.700 [0.685, 0.714] |
| 3 s | m30, 3 s map, adapted | 0.570 [0.538, 0.602] | 0.851 [0.799, 0.908] | 1.461 [1.365, 1.568] | 0.497 [0.481, 0.514] | 0.833 [0.822, 0.844] | 0.667 [0.649, 0.686] |
| 3 s | m9 | 0.431 [0.403, 0.458] | 1.447 [1.324, 1.650] | 1.098 [1.019, 1.180] | 0.425 [0.410, 0.440] | 0.771 [0.757, 0.785] | 0.659 [0.642, 0.676] |
| 3 s | m9, adapted | 0.557 [0.521, 0.590] | 0.911 [0.843, 0.987] | 1.428 [1.331, 1.532] | 0.504 [0.486, 0.522] | 0.819 [0.806, 0.832] | 0.641 [0.621, 0.661] |
| 3 s | mean map of the category | 0.421 [0.386, 0.457] | 1.115 [1.044, 1.188] | 1.045 [0.960, 1.133] | 0.420 [0.402, 0.439] | 0.779 [0.762, 0.794] | 0.526 [0.503, 0.549] |
| 3 s | centered Gaussian | 0.133 [0.100, 0.167] | 1.541 [1.479, 1.603] | 0.360 [0.284, 0.439] | 0.302 [0.290, 0.316] | 0.612 [0.590, 0.635] | 0.497 [0.473, 0.523] |
| 3 s | noise ceiling | 0.843 [0.826, 0.859] |  |  |  |  |  |
| 7 s | `mdsem_dinov2` | 0.739 [0.715, 0.759] | 0.412 [0.383, 0.447] | 1.530 [1.446, 1.633] | 0.665 [0.650, 0.678] | 0.829 [0.819, 0.839] | 0.750 [0.737, 0.763] |
| 7 s | m30, 3 s map | 0.465 [0.435, 0.495] | 0.771 [0.730, 0.816] | 0.995 [0.910, 1.110] | 0.528 [0.515, 0.540] | 0.764 [0.752, 0.777] | 0.686 [0.672, 0.701] |
| 7 s | m30, 3 s map, adapted | 0.548 [0.520, 0.575] | 0.672 [0.634, 0.713] | 1.129 [1.053, 1.227] | 0.554 [0.540, 0.567] | 0.784 [0.773, 0.795] | 0.655 [0.639, 0.671] |
| 7 s | m9 | 0.447 [0.418, 0.474] | 1.156 [1.050, 1.313] | 0.910 [0.836, 0.998] | 0.516 [0.502, 0.529] | 0.739 [0.725, 0.752] | 0.638 [0.622, 0.653] |
| 7 s | m9, adapted | 0.518 [0.485, 0.549] | 0.755 [0.709, 0.803] | 1.053 [0.974, 1.148] | 0.527 [0.513, 0.543] | 0.760 [0.747, 0.773] | 0.613 [0.596, 0.631] |
| 7 s | mean map of the category | 0.396 [0.364, 0.428] | 0.896 [0.840, 0.954] | 0.778 [0.718, 0.840] | 0.478 [0.461, 0.496] | 0.719 [0.705, 0.734] | 0.524 [0.506, 0.543] |
| 7 s | centered Gaussian | 0.220 [0.186, 0.253] | 1.096 [1.042, 1.154] | 0.436 [0.374, 0.502] | 0.410 [0.395, 0.425] | 0.630 [0.612, 0.649] | 0.501 [0.481, 0.522] |
| 7 s | noise ceiling | 0.865 [0.851, 0.877] |  |  |  |  |  |

The next table shows the paired differences to the other maps.

<!-- table: measures mdsem_dinov2:category_mean mdsem_dinov2:m30_3s mdsem_dinov2:m30_3s_adapted mdsem_dinov2:m9 mdsem_dinov2:m9_adapted -->

| Duration | Map | CC | KLD | NSS | SIM | AUC-Judd | sAUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 s | `mdsem_dinov2` minus mean map of the category | 0.191 [0.160, 0.222] | -0.319 [-0.378, -0.261] | 0.844 [0.711, 0.990] | 0.115 [0.100, 0.131] | 0.041 [0.034, 0.049] | 0.164 [0.143, 0.187] |
| 1 s | `mdsem_dinov2` minus m30, 3 s map | 0.291 [0.257, 0.324] | -0.651 [-0.726, -0.584] | 1.013 [0.876, 1.145] | 0.187 [0.171, 0.201] | 0.093 [0.081, 0.105] | 0.029 [0.015, 0.044] |
| 1 s | `mdsem_dinov2` minus m30, 3 s map, adapted | 0.097 [0.067, 0.128] | -0.168 [-0.214, -0.124] | 0.437 [0.311, 0.569] | 0.063 [0.050, 0.076] | 0.017 [0.012, 0.022] | 0.059 [0.046, 0.072] |
| 1 s | `mdsem_dinov2` minus m9 | 0.293 [0.259, 0.326] | -1.098 [-1.465, -0.912] | 1.094 [0.952, 1.242] | 0.183 [0.166, 0.199] | 0.104 [0.090, 0.119] | 0.056 [0.035, 0.075] |
| 1 s | `mdsem_dinov2` minus m9, adapted | 0.101 [0.069, 0.130] | -0.209 [-0.263, -0.154] | 0.492 [0.350, 0.630] | 0.044 [0.029, 0.059] | 0.020 [0.013, 0.026] | 0.069 [0.054, 0.086] |
| 3 s | `mdsem_dinov2` minus mean map of the category | 0.312 [0.279, 0.348] | -0.542 [-0.610, -0.484] | 0.897 [0.795, 1.016] | 0.190 [0.173, 0.209] | 0.092 [0.079, 0.107] | 0.229 [0.204, 0.256] |
| 3 s | `mdsem_dinov2` minus m30, 3 s map | 0.268 [0.237, 0.299] | -0.481 [-0.527, -0.439] | 0.719 [0.630, 0.810] | 0.173 [0.156, 0.188] | 0.073 [0.064, 0.082] | 0.055 [0.045, 0.065] |
| 3 s | `mdsem_dinov2` minus m30, 3 s map, adapted | 0.163 [0.132, 0.194] | -0.278 [-0.323, -0.237] | 0.482 [0.399, 0.567] | 0.113 [0.099, 0.127] | 0.037 [0.031, 0.045] | 0.087 [0.074, 0.102] |
| 3 s | `mdsem_dinov2` minus m9 | 0.302 [0.269, 0.333] | -0.874 [-1.077, -0.751] | 0.844 [0.746, 0.942] | 0.185 [0.167, 0.203] | 0.100 [0.089, 0.112] | 0.095 [0.080, 0.111] |
| 3 s | `mdsem_dinov2` minus m9, adapted | 0.176 [0.143, 0.210] | -0.338 [-0.405, -0.279] | 0.514 [0.419, 0.612] | 0.107 [0.090, 0.123] | 0.052 [0.042, 0.062] | 0.114 [0.096, 0.134] |
| 7 s | `mdsem_dinov2` minus mean map of the category | 0.342 [0.308, 0.377] | -0.484 [-0.538, -0.433] | 0.752 [0.671, 0.844] | 0.187 [0.168, 0.205] | 0.110 [0.097, 0.124] | 0.226 [0.206, 0.247] |
| 7 s | `mdsem_dinov2` minus m30, 3 s map | 0.274 [0.248, 0.303] | -0.358 [-0.394, -0.326] | 0.535 [0.477, 0.594] | 0.137 [0.125, 0.149] | 0.065 [0.058, 0.073] | 0.064 [0.056, 0.073] |
| 7 s | `mdsem_dinov2` minus m30, 3 s map, adapted | 0.190 [0.166, 0.216] | -0.260 [-0.292, -0.231] | 0.401 [0.353, 0.454] | 0.111 [0.099, 0.123] | 0.045 [0.039, 0.051] | 0.095 [0.084, 0.107] |
| 7 s | `mdsem_dinov2` minus m9 | 0.291 [0.266, 0.319] | -0.743 [-0.903, -0.638] | 0.620 [0.563, 0.680] | 0.148 [0.135, 0.161] | 0.090 [0.081, 0.101] | 0.112 [0.100, 0.127] |
| 7 s | `mdsem_dinov2` minus m9, adapted | 0.220 [0.193, 0.251] | -0.342 [-0.383, -0.305] | 0.477 [0.419, 0.542] | 0.137 [0.123, 0.151] | 0.069 [0.061, 0.080] | 0.137 [0.121, 0.154] |

The next table shows the CC in each category. Each category has 27 test images.

<!-- table: categories mdsem_dinov2 m30_3s m30_3s_adapted m9_adapted category_mean noise_ceiling -->

| Duration | Category | `mdsem_dinov2` | m30, 3 s map | m30, 3 s map, adapted | m9, adapted | mean map of the category | noise ceiling |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 s | desktop | 0.579 [0.531, 0.618] | 0.294 [0.246, 0.345] | 0.474 [0.432, 0.517] | 0.446 [0.398, 0.488] | 0.372 [0.331, 0.411] | 0.691 [0.642, 0.732] |
| 1 s | mobile | 0.725 [0.633, 0.780] | 0.384 [0.315, 0.455] | 0.574 [0.483, 0.646] | 0.583 [0.534, 0.629] | 0.530 [0.445, 0.591] | 0.810 [0.759, 0.850] |
| 1 s | poster | 0.629 [0.558, 0.685] | 0.391 [0.345, 0.434] | 0.604 [0.570, 0.645] | 0.589 [0.530, 0.646] | 0.466 [0.410, 0.509] | 0.788 [0.748, 0.817] |
| 1 s | web | 0.582 [0.522, 0.638] | 0.283 [0.223, 0.340] | 0.475 [0.424, 0.525] | 0.494 [0.436, 0.554] | 0.383 [0.337, 0.421] | 0.718 [0.659, 0.767] |
| 3 s | desktop | 0.693 [0.650, 0.732] | 0.424 [0.378, 0.481] | 0.518 [0.465, 0.581] | 0.466 [0.394, 0.533] | 0.348 [0.288, 0.401] | 0.818 [0.786, 0.844] |
| 3 s | mobile | 0.821 [0.780, 0.854] | 0.472 [0.411, 0.541] | 0.567 [0.502, 0.633] | 0.593 [0.530, 0.648] | 0.511 [0.441, 0.566] | 0.878 [0.840, 0.905] |
| 3 s | poster | 0.738 [0.684, 0.781] | 0.554 [0.508, 0.596] | 0.649 [0.579, 0.699] | 0.607 [0.522, 0.672] | 0.414 [0.320, 0.506] | 0.855 [0.830, 0.880] |
| 3 s | web | 0.680 [0.606, 0.733] | 0.411 [0.345, 0.469] | 0.547 [0.476, 0.601] | 0.563 [0.502, 0.620] | 0.413 [0.358, 0.463] | 0.816 [0.777, 0.848] |
| 7 s | desktop | 0.720 [0.678, 0.754] | 0.441 [0.390, 0.498] | 0.508 [0.456, 0.562] | 0.468 [0.398, 0.537] | 0.312 [0.253, 0.366] | 0.849 [0.824, 0.869] |
| 7 s | mobile | 0.825 [0.792, 0.850] | 0.495 [0.424, 0.570] | 0.589 [0.525, 0.652] | 0.592 [0.532, 0.646] | 0.473 [0.413, 0.526] | 0.903 [0.882, 0.920] |
| 7 s | poster | 0.740 [0.689, 0.776] | 0.508 [0.457, 0.558] | 0.585 [0.535, 0.634] | 0.533 [0.469, 0.595] | 0.412 [0.333, 0.485] | 0.868 [0.838, 0.890] |
| 7 s | web | 0.670 [0.627, 0.710] | 0.414 [0.366, 0.464] | 0.510 [0.466, 0.551] | 0.480 [0.426, 0.532] | 0.387 [0.338, 0.436] | 0.833 [0.803, 0.860] |

## Limits

- All 18 viewers of the test images also viewed training images. The scores and their intervals describe new screenshots for known viewers. They do not contain the uncertainty from the choice of viewers.
- Only `mdsem_dinov2` was trained on gaze data from these viewers. m30 was trained on natural images and on information visualizations. m9 was trained on other data to predict which elements people mark as important. It may have been trained on some of the test images, because UEyes takes webpages and posters from Imp1k. The maps of m9 and m30 are exactly zero for 15 % and 4 % of the cells on average, which raises their KLD.
- All gaze data come from one study.
- The recorded gaze positions were too high. A constant shift for each viewer corrects them. In the upper 20 % of the screenshots, the corrected positions are still 24 to 32 screen pixels too high. Fixations from the first second are still 16 pixels too high, which affects the 1 s map most.
- The test images were scored in two rounds, because the first round revealed the wrong positions. `docs/training.md` describes both rounds.
- UEyes covers four categories. Other interfaces were not tested.
- The map shows the expected gaze of a group. Single persons can look elsewhere.

## Reproduce

The tables are computed from `scores/ueyes_test.csv`. `uv run --no-sync python scripts/write_tables.py --check` recomputes them. The commands below train the model and score it.

```
uv sync --extra cu132 --group dev
uv run --no-sync python scripts/download.py manifests/datasets.toml
uv run --no-sync python scripts/train.py --config configs/mdsem_dinov2.toml
uv run --no-sync python scripts/predict.py \
    runs/mdsem_dinov2-lr0.0003-nss_weight1-seed1 \
    runs/mdsem_dinov2-lr0.0003-nss_weight1-seed2 \
    runs/mdsem_dinov2-lr0.0003-nss_weight1-seed3
uv run --no-sync python scripts/evaluate.py \
    mdsem_dinov2=runs/mdsem_dinov2-lr0.0003-nss_weight1-seed1/predictions/test \
    mdsem_dinov2=runs/mdsem_dinov2-lr0.0003-nss_weight1-seed2/predictions/test \
    mdsem_dinov2=runs/mdsem_dinov2-lr0.0003-nss_weight1-seed3/predictions/test
uv run --no-sync python scripts/compare.py results/scores.csv
```
