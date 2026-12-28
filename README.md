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

`uv run --no-sync` keeps this environment. A plain `uv run` replaces PyTorch with the build from PyPI.

## Download data

```
uv run --no-sync python scripts/download.py manifests/datasets.toml
```

The files go to `data/`. Set the environment variable `UIM_MODELS_DATA` to use another directory. All scripts read it.

The script skips files that are present with the right checksum, so it resumes after an interruption. An entry with `members` downloads only the matching files of a remote ZIP archive. Files with the right size are then skipped, and one checksum covers all files at the end. The first download prints this checksum for the manifest.

## Models

`ImportanceModel` follows UMSI (Fosco et al., UIST 2020). `MultiDurationModel` follows MD-SEM (Fosco et al., CVPR 2020) with the UEyes durations of 1 s, 3 s, and 7 s. Both use a DINOv2 encoder. The deviations from the papers are listed in `src/uim_models/models.py` and `src/uim_models/training.py`. The ResNet-50 configuration is a comparison for research. Its weights cannot be exported. Weights trained on UEyes are for research only until a legal check of the screenshot rights.

## Train, predict, and evaluate

`splits/ueyes.csv` assigns each UEyes image to training, validation, or test. Its image names, categories, and blocks come from UEyes (Jiang et al., CHI 2023, CC BY 4.0). The gaze maps are computed from the eye tracker logs, because the published maps show the gaze at the end of each fixation. `offsets/ueyes.csv` contains a shift for each viewer, because the recorded positions lie above the content that the viewers looked at. `docs/ueyes.md` explains the maps, the split, and the baselines. `docs/training.md` contains the protocol and the results. `model_cards/` describes each trained model.

```
uv run --no-sync python scripts/train.py --config configs/umsi_dinov2.toml --search   # compare settings
uv run --no-sync python scripts/train.py --config configs/umsi_dinov2.toml            # chosen settings
uv run --no-sync python scripts/predict.py runs/umsi_dinov2-lr0.0003-seed1 runs/umsi_dinov2-lr0.0003-seed2
uv run --no-sync python scripts/evaluate.py \
    ours=runs/umsi_dinov2-lr0.0003-seed1/predictions/test \
    ours=runs/umsi_dinov2-lr0.0003-seed2/predictions/test
uv run --no-sync python scripts/compare.py results/scores.csv --reference category_mean
```

`--search` trains every combination in the `[search]` table of the configuration with all seeds. A rerun skips finished runs and resumes an interrupted one. Two runs with the same seed on the same machine give identical weights. A resumed run differs slightly from an uninterrupted one. Training on UEyes needs about 11 GB of main memory and 3 GB of GPU memory.

`evaluate.py` scores every image and writes one row per model, seed, duration, and image. Folders with the same name are seeds of one model. The file also contains two baselines without image content: a centered Gaussian and the mean training map of the category. `--subset val` scores the validation images. The folder of another model holds `<duration>s/<id>.npy` maps that cover the screenshot at any resolution.

`compare.py` averages the scores over seeds and images. It prints means, 95 % intervals, and the paired differences to each model or baseline after `--reference`. It also prints the noise ceiling, which is the expected CC of a perfect model.

`scores/ueyes_test.csv` contains the scores of every test image for the new models, m9, m30, and the baselines. Its image names and categories come from UEyes. `compare.py` needs only this file, so the statistics can be checked without the dataset and without a GPU. `scripts/write_tables.py` writes the result tables of `docs/` and `model_cards/` from the same file. A test fails if a table and the scores differ.

`scripts/predict_uim.py` writes the maps of m9 and m30 for the comparison with the original models. `scripts/adapt_maps.py` adapts these maps to UEyes with a blur, a power function, and the mean map of the category. `uv sync --extra cu132 --group dev --group uim` installs UIM 3.3.0, which downloads their weights (244 MB) on the first use.
