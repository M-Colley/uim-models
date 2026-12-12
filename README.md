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
uv sync --extra cu128 --group dev   # training machine with CUDA 12.8
uv sync --extra cpu --group dev     # CI and CPU-only evaluation
```

## Download data

```
uv run python scripts/download.py manifests/datasets.toml data/
```

The script skips files that are present with the right checksum, so it resumes after an interruption.
