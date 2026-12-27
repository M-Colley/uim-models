from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from uim_models.ueyes import CSV_COLUMNS

# The small test tensors are far slower on many OpenMP threads, above all on a busy machine.
torch.set_num_threads(min(4, torch.get_num_threads()))


def write_log(root: Path, viewer: str, rows: list[tuple]) -> None:
    """Write `(file name, onset, duration, x, y, sample x, sample y, sample valid)` rows."""
    folder = root / "eyetracker_logs"
    folder.mkdir(exist_ok=True)
    columns = ["MEDIA_NAME", "FPOGS", "FPOGD", "FPOGX", "FPOGY", "BPOGX", "BPOGY", "BPOGV"]
    log = pd.DataFrame(rows, columns=columns)
    log.to_csv(folder / f"1_{viewer}_fixations.csv", index=False)


@pytest.fixture
def ueyes_root(tmp_path: Path) -> Path:
    """
    Synthetic UEyes: 40 train and 8 test images of random noise, seen by four viewers.

    `t0` shows the test image `s0` in other colors, and `t2` copies the train image `t1`.
    Names that end in 7 are JPEG files, as are a third of the real files.
    """
    rng = np.random.default_rng(0)
    root = tmp_path / "UEyes_dataset"
    names = [f"t{i}" for i in range(40)] + [f"s{i}" for i in range(8)]
    (root / "images").mkdir(parents=True)
    pixels = {n: rng.integers(0, 256, (8, 8, 3), dtype=np.uint8) for n in names}
    pixels["t0"], pixels["t2"] = 255 - pixels["s0"], pixels["t1"]
    files = {n: f"{n}.jpg" if n.endswith("7") else f"{n}.png" for n in names}
    for name in names:
        size = (80, 40) if name.endswith(("0", "2", "4")) else (40, 80)
        image = Image.fromarray(pixels[name]).resize(size, Image.Resampling.BICUBIC)
        image.save(root / "images" / files[name])
    for viewer in ("KH001", "KH002", "KH003", "KH004"):
        rows = [
            (file, onset, 0.4, *rng.uniform(0.4, 0.6, 4), 1)
            for file in files.values()
            for onset in np.arange(0, 7, 0.5)
        ]
        write_log(root, viewer, rows)
    categories = ["web", "desktop", "mobile", "poster"]
    pd.DataFrame(
        {
            CSV_COLUMNS["name"]: list(files.values()),
            CSV_COLUMNS["category"]: [categories[i % 4] for i in range(len(names))],
            CSV_COLUMNS["block"]: ["1", "1,00E+00"] * (len(names) // 2),
            CSV_COLUMNS["split"]: ["train"] * 40 + ["test"] * 8,
        }
    ).to_csv(root / "image_types.csv", sep=";", index=False)
    return root
