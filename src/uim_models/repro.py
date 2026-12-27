"""Seeds, deterministic algorithms, and a record of the training environment."""

import json
import os
import platform
import random
import subprocess
import sys
from datetime import UTC, datetime
from functools import cache
from importlib import metadata
from pathlib import Path

import numpy as np

_PACKAGES = (
    "lightning",
    "numpy",
    "pillow",
    "pysaliency",
    "safetensors",
    "scikit-learn",
    "scipy",
    "timm",
    "torch",
    "torchvision",
)


def seed_everything(seed: int) -> None:
    """
    Seed Python, NumPy, and PyTorch and request deterministic algorithms.

    Call it before the first CUDA operation, because cuBLAS reads
    `CUBLAS_WORKSPACE_CONFIG` when the CUDA context starts. Operations without
    a deterministic implementation emit a warning instead of an error.
    """
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 (libraries that use the global generator)
    import torch

    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False


def _git(*args: str) -> str | None:
    try:
        result = subprocess.run(["git", *args], capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def _version(package: str) -> str | None:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


@cache
def environment() -> dict[str, object]:
    """
    Versions, hardware, and the git commit at the first call.

    One process trains for hours, and the repository may change in the meantime.
    """
    import torch

    status = _git("status", "--porcelain")
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": None if status is None else bool(status),
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "packages": {name: _version(name) for name in _PACKAGES},
    }


def write_environment(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"time_utc": datetime.now(UTC).isoformat(timespec="seconds")} | environment()
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
