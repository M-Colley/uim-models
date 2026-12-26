from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from uim_models.ueyes import CSV_COLUMNS

# The small test tensors are far slower on many OpenMP threads, above all on a busy machine.
torch.set_num_threads(min(4, torch.get_num_threads()))


@pytest.fixture
def ueyes_root(tmp_path: Path) -> Path:
    """
    Synthetic UEyes: 40 train and 8 test images of random noise.

    `t0` copies the test image `s0`, and `t2` copies the train image `t1`. Names that
    end in 7 are JPEG files, as are a third of the real files.
    """
    rng = np.random.default_rng(0)
    root = tmp_path / "UEyes_dataset"
    names = [f"t{i}" for i in range(40)] + [f"s{i}" for i in range(8)]
    (root / "images").mkdir(parents=True)
    pixels = {n: rng.integers(0, 256, (8, 8, 3), dtype=np.uint8) for n in names}
    pixels["t0"], pixels["t2"] = pixels["s0"], pixels["t1"]
    files = {n: f"{n}.jpg" if n.endswith("7") else f"{n}.png" for n in names}
    for name in names:
        width, height = (80, 40) if name.endswith(("0", "2", "4")) else (40, 80)
        image = Image.fromarray(pixels[name]).resize((width, height), Image.Resampling.NEAREST)
        image.save(root / "images" / files[name])
        for duration in (1, 3, 7):
            fix = np.zeros((height, width), dtype=np.uint8)
            fix[rng.integers(0, height, 6), rng.integers(0, width, 6)] = 255
            heat = np.ones((height, width), dtype=np.uint8)
            heat[fix > 0] = 255
            for kind, array in (("fixmaps", fix), ("heatmaps", heat)):
                folder = root / "saliency_maps" / f"{kind}_{duration}s"
                folder.mkdir(parents=True, exist_ok=True)
                Image.fromarray(array).save(folder / files[name])
    categories = ["webpage", "desktop", "mobile", "poster"]
    pd.DataFrame(
        {
            CSV_COLUMNS["name"]: list(files.values()),
            CSV_COLUMNS["category"]: [categories[i % 4] for i in range(len(names))],
            CSV_COLUMNS["block"]: 1,
            CSV_COLUMNS["split"]: ["train"] * 40 + ["test"] * 8,
        }
    ).to_csv(root / "image_types.csv", index=False)
    return root
