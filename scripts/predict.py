"""
Write `<run>/predictions/<duration>s/<id>.npy` for the test images.

Each map covers the screenshot without padding and is float16 with maximum 1. A density
would underflow float16. All measures in `evaluate.py` ignore the scale.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from uim_models.data import data_dir
from uim_models.training import load_run
from uim_models.ueyes import Gaze, UEyes


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args(argv)
    module = load_run(args.run)
    config = module.config
    device = "cuda" if torch.cuda.is_available() else "cpu"
    module.to(device)
    data = UEyes(Gaze(data_dir() / config["data"]), Path(config["split"]), "test", config["size"])
    for index in range(len(data)):
        item = data[index]
        with torch.inference_mode():
            pred, _ = module.model(item["image"][None].to(device), item["mask"][None].to(device))
        rows, cols = torch.nonzero(item["mask"][0], as_tuple=True)
        crop = pred[0, :, rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1].cpu().numpy()
        for duration, density in zip(module.durations, crop, strict=True):
            path = args.run / "predictions" / f"{duration}s" / f"{item['id']}.npy"
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, (density / density.max()).astype(np.float16))
    print(f"{args.run}: {len(data)} test images")


if __name__ == "__main__":
    main()
