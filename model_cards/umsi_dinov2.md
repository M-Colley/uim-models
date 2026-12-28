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

UEyes (Jiang et al., CHI 2023, https://doi.org/10.5281/zenodo.8010312, CC BY 4.0) contains webpages, desktop interfaces, mobile interfaces, and posters. The model was trained on 1,642 screenshots, and 183 other screenshots determined its settings. The target maps are computed from the fixation logs. `docs/ueyes.md` describes the maps and the split.

## Results

`umsi_dinov2` predicts the gaze better than the mean map of the category. Its correlation coefficient (CC) with the measured map is higher by 0.324. It reaches 86 % of the noise ceiling, which is the expected CC of a perfect model. The disagreement between viewers limits this value. At 7 s, `mdsem_dinov2` reaches the same level. The difference in CC (UMSI minus MD-SEM) is -0.001 [-0.010, 0.008] and not statistically significant.

The table shows means over the 108 test images of UEyes with 95 % bootstrap intervals over images. The scores of an image are averaged over the three seeds. The mean map of the category and the centered Gaussian ignore the content of the screenshot. The other measures are the Kullback-Leibler divergence (KLD), the normalized scanpath saliency (NSS), the similarity (SIM), and two variants of the area under the curve (AUC). AUC-Judd compares the fixated pixels with all other pixels of the image. Shuffled AUC (sAUC) compares them with the fixations on other images. A lower KLD is better. For all other measures, a higher value is better.

| Duration | Map | CC | KLD | NSS | SIM | AUC-Judd | sAUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 7 s | `umsi_dinov2` | 0.742 [0.718, 0.763] | 0.414 [0.382, 0.450] | 1.552 [1.469, 1.655] | 0.665 [0.650, 0.679] | 0.835 [0.825, 0.845] | 0.742 [0.728, 0.754] |
| 7 s | mean map of the category | 0.418 [0.387, 0.448] | 0.887 [0.831, 0.944] | 0.838 [0.778, 0.898] | 0.479 [0.463, 0.497] | 0.735 [0.721, 0.749] | 0.524 [0.505, 0.542] |
| 7 s | centered Gaussian | 0.197 [0.162, 0.231] | 1.143 [1.087, 1.203] | 0.394 [0.328, 0.461] | 0.397 [0.382, 0.413] | 0.619 [0.599, 0.638] | 0.500 [0.478, 0.522] |
| 7 s | noise ceiling | 0.862 [0.849, 0.875] |  |  |  |  |  |

The next table shows the paired differences to the mean map of the category.

| Duration | CC | KLD | NSS | SIM | AUC-Judd | sAUC |
| --- | --- | --- | --- | --- | --- | --- |
| 7 s | 0.324 [0.293, 0.356] | -0.473 [-0.523, -0.425] | 0.715 [0.639, 0.798] | 0.186 [0.168, 0.204] | 0.101 [0.089, 0.113] | 0.218 [0.198, 0.239] |

The next table shows the CC in each category.

| Duration | Category | n | CC | Mean map of the category | Noise ceiling |
| --- | --- | --- | --- | --- | --- |
| 7 s | desktop | 27 | 0.711 [0.659, 0.748] | 0.337 [0.279, 0.391] | 0.852 [0.829, 0.871] |
| 7 s | mobile | 27 | 0.827 [0.796, 0.853] | 0.493 [0.438, 0.545] | 0.906 [0.885, 0.923] |
| 7 s | poster | 27 | 0.749 [0.698, 0.787] | 0.435 [0.359, 0.505] | 0.864 [0.833, 0.887] |
| 7 s | web | 27 | 0.681 [0.641, 0.718] | 0.406 [0.357, 0.455] | 0.821 [0.790, 0.849] |

## Limits

- All 18 viewers of the test images also viewed training images. The scores describe new screenshots and known viewers.
- All gaze data come from one study.
- UEyes covers four categories. Other interfaces were not tested.
- The map shows the expected gaze of a group. Single persons can look elsewhere.

## Reproduce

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
