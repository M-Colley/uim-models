# uim-models

This repository trains and evaluates saliency and aesthetics models for User Interface Metrics (UIM), https://github.com/M-Colley/user-interface-metrics.
Its goal is models whose code, weights, and training data allow commercial use.
The code is MIT licensed.
Trained weights get a permissive license and a DOI.

## Rules

- Models are implemented from their papers. No code is copied from repositories without a license or with non-commercial terms.
- No model is fine-tuned from restricted weights or trained on outputs of restricted models.
- Training data and pretrained weights must allow commercial use and the release of trained weights. `licenses.md` records the verdict for each candidate.
- Data is never committed. `manifests/datasets.toml` records the source, license, SHA-256, and size of each file. A dataset downloads only after the maintainer sets `approved = true`.

## Setup

```
uv sync --extra cu132 --group dev   # training machine with CUDA 13.2
uv sync --extra cpu --group dev     # CI and CPU-only evaluation
```

## Download data

```
uv run python scripts/download.py manifests/datasets.toml
```

The files go to `data/`. Set the environment variable `UIM_MODELS_DATA` to use another directory. All scripts read it.

The script skips files that are present with the right checksum, so it resumes after an interruption. An entry with `members` downloads only the matching files of a remote ZIP archive. Files with the right size are then skipped, and one checksum covers all files at the end. The first download prints this checksum for the manifest.

## Models

`ImportanceModel` follows UMSI (Fosco et al., UIST 2020). `MultiDurationModel` follows MD-SEM (Fosco et al., CVPR 2020) with the UEyes durations of 1 s, 3 s, and 7 s. Both use a DINOv2 encoder. The deviations from the papers are listed in `src/uim_models/models.py` and `src/uim_models/training.py`. The ResNet-50 configuration is a comparison for research. Its weights cannot be exported. Weights trained on UEyes are for research only until a legal check of the screenshot rights.

## Train, predict, and evaluate

`splits/ueyes.csv` assigns each UEyes image to training, validation, or test. Its image names, categories, and blocks come from UEyes (Jiang et al., CHI 2023, CC BY 4.0). The gaze maps are computed from the eye tracker logs, because the published maps show the gaze at the end of each fixation. `docs/ueyes.md` explains the maps, the split, and the baselines. A rerun of the training resumes from the last checkpoint.

```
uv run python scripts/train.py --config configs/mdsem_dinov2.toml   # all seeds
uv run python scripts/predict.py runs/mdsem_dinov2-seed1
uv run python scripts/evaluate.py ours=runs/mdsem_dinov2-seed1/predictions
```

A prediction folder of another model holds `<duration>s/<id>.npy` maps that cover the screenshot at any resolution. `evaluate.py` adds two baselines without image content: a centered Gaussian and the mean training map of the category. `--reference` selects the model or baseline for the paired differences.
