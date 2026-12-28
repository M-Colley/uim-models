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

UEyes (Jiang et al., CHI 2023, https://doi.org/10.5281/zenodo.8010312, CC BY 4.0) contains webpages, desktop interfaces, mobile interfaces, and posters. The model was trained on 1,642 screenshots, and 183 other screenshots determined its settings. The target maps are computed from the fixation logs. `docs/ueyes.md` describes the maps and the split.

## Results

`mdsem_dinov2` predicts the gaze better than the mean map of the category at all three durations. Its correlation coefficient (CC) with the measured map is higher by 0.179 at 1 s, 0.294 at 3 s, and 0.325 at 7 s. It reaches 86 % to 88 % of the noise ceiling, which is the expected CC of a perfect model. The disagreement between viewers limits this value.

The table shows means over the 108 test images of UEyes with 95 % bootstrap intervals over images. The scores of an image are averaged over the three seeds. The mean map of the category and the centered Gaussian ignore the content of the screenshot. The other measures are the Kullback-Leibler divergence (KLD), the normalized scanpath saliency (NSS), the similarity (SIM), and two variants of the area under the curve (AUC). AUC-Judd compares the fixated pixels with all other pixels of the image. Shuffled AUC (sAUC) compares them with the fixations on other images. A lower KLD is better. For all other measures, a higher value is better.

| Duration | Map | CC | KLD | NSS | SIM | AUC-Judd | sAUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 s | `mdsem_dinov2` | 0.633 [0.600, 0.664] | 0.999 [0.924, 1.082] | 2.291 [2.141, 2.460] | 0.487 [0.466, 0.508] | 0.892 [0.884, 0.899] | 0.682 [0.664, 0.700] |
| 1 s | mean map of the category | 0.454 [0.426, 0.484] | 1.304 [1.221, 1.386] | 1.479 [1.395, 1.572] | 0.374 [0.355, 0.393] | 0.856 [0.846, 0.866] | 0.527 [0.506, 0.550] |
| 1 s | centered Gaussian | 0.081 [0.053, 0.108] | 2.084 [2.014, 2.154] | 0.256 [0.166, 0.346] | 0.200 [0.190, 0.210] | 0.602 [0.577, 0.627] | 0.489 [0.461, 0.517] |
| 1 s | noise ceiling | 0.734 [0.704, 0.762] |  |  |  |  |  |
| 3 s | `mdsem_dinov2` | 0.736 [0.707, 0.761] | 0.575 [0.530, 0.625] | 1.991 [1.877, 2.116] | 0.611 [0.593, 0.629] | 0.875 [0.866, 0.883] | 0.744 [0.729, 0.759] |
| 3 s | mean map of the category | 0.442 [0.408, 0.476] | 1.098 [1.032, 1.168] | 1.127 [1.042, 1.217] | 0.422 [0.405, 0.441] | 0.794 [0.779, 0.809] | 0.527 [0.504, 0.550] |
| 3 s | centered Gaussian | 0.100 [0.066, 0.136] | 1.610 [1.545, 1.676] | 0.275 [0.193, 0.359] | 0.288 [0.275, 0.301] | 0.588 [0.564, 0.613] | 0.495 [0.470, 0.522] |
| 3 s | noise ceiling | 0.837 [0.819, 0.853] |  |  |  |  |  |
| 7 s | `mdsem_dinov2` | 0.743 [0.719, 0.764] | 0.413 [0.383, 0.447] | 1.559 [1.472, 1.668] | 0.664 [0.650, 0.678] | 0.835 [0.825, 0.844] | 0.745 [0.731, 0.758] |
| 7 s | mean map of the category | 0.418 [0.387, 0.448] | 0.887 [0.831, 0.944] | 0.838 [0.778, 0.898] | 0.479 [0.463, 0.497] | 0.735 [0.721, 0.749] | 0.524 [0.505, 0.542] |
| 7 s | centered Gaussian | 0.197 [0.162, 0.231] | 1.143 [1.087, 1.203] | 0.394 [0.328, 0.461] | 0.397 [0.382, 0.413] | 0.619 [0.599, 0.638] | 0.500 [0.478, 0.522] |
| 7 s | noise ceiling | 0.862 [0.849, 0.875] |  |  |  |  |  |

The next table shows the paired differences to the mean map of the category.

| Duration | CC | KLD | NSS | SIM | AUC-Judd | sAUC |
| --- | --- | --- | --- | --- | --- | --- |
| 1 s | 0.179 [0.150, 0.210] | -0.305 [-0.367, -0.249] | 0.811 [0.680, 0.960] | 0.114 [0.098, 0.130] | 0.036 [0.029, 0.044] | 0.155 [0.134, 0.179] |
| 3 s | 0.294 [0.261, 0.329] | -0.524 [-0.588, -0.467] | 0.864 [0.762, 0.980] | 0.189 [0.170, 0.208] | 0.081 [0.069, 0.094] | 0.218 [0.193, 0.245] |
| 7 s | 0.325 [0.292, 0.358] | -0.473 [-0.526, -0.424] | 0.722 [0.642, 0.814] | 0.185 [0.167, 0.204] | 0.100 [0.088, 0.113] | 0.221 [0.202, 0.243] |

The next table shows the CC in each category.

| Duration | Category | n | CC | Mean map of the category | Noise ceiling |
| --- | --- | --- | --- | --- | --- |
| 1 s | desktop | 27 | 0.572 [0.523, 0.618] | 0.384 [0.345, 0.420] | 0.661 [0.604, 0.710] |
| 1 s | mobile | 27 | 0.733 [0.644, 0.785] | 0.549 [0.465, 0.610] | 0.806 [0.747, 0.851] |
| 1 s | poster | 27 | 0.633 [0.565, 0.685] | 0.492 [0.440, 0.535] | 0.749 [0.684, 0.794] |
| 1 s | web | 27 | 0.594 [0.531, 0.651] | 0.390 [0.344, 0.428] | 0.700 [0.639, 0.752] |
| 3 s | desktop | 27 | 0.703 [0.658, 0.742] | 0.373 [0.313, 0.428] | 0.809 [0.772, 0.836] |
| 3 s | mobile | 27 | 0.826 [0.783, 0.861] | 0.528 [0.463, 0.579] | 0.882 [0.843, 0.909] |
| 3 s | poster | 27 | 0.723 [0.666, 0.768] | 0.436 [0.348, 0.521] | 0.847 [0.820, 0.873] |
| 3 s | web | 27 | 0.691 [0.613, 0.746] | 0.431 [0.375, 0.484] | 0.802 [0.763, 0.835] |
| 7 s | desktop | 27 | 0.730 [0.685, 0.763] | 0.337 [0.279, 0.391] | 0.852 [0.829, 0.871] |
| 7 s | mobile | 27 | 0.828 [0.795, 0.853] | 0.493 [0.438, 0.545] | 0.906 [0.885, 0.923] |
| 7 s | poster | 27 | 0.738 [0.681, 0.776] | 0.435 [0.359, 0.505] | 0.864 [0.833, 0.887] |
| 7 s | web | 27 | 0.676 [0.631, 0.716] | 0.406 [0.357, 0.455] | 0.821 [0.790, 0.849] |

## Limits

- All 18 viewers of the test images also viewed training images. The scores describe new screenshots and known viewers.
- All gaze data come from one study.
- UEyes covers four categories. Other interfaces were not tested.
- The map shows the expected gaze of a group. Single persons can look elsewhere.

## Reproduce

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
