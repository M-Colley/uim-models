"""
Write `<run>/predictions/<subset>/<duration>s/<id>.npy` for each run.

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
    parser.add_argument("runs", nargs="+", type=Path, metavar="RUN")
    parser.add_argument("--subset", choices=["val", "test"], default="test")
    args = parser.parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for run in args.runs:
        module = load_run(run).to(device)
        config = module.config
        # Only the images and masks are used, so the offsets do not matter here.
        gaze = Gaze(data_dir() / config["data"])
        data = UEyes(gaze, Path(config["split"]), args.subset, config["size"])
        for index in range(len(data)):
            item = data[index]
            batch = {key: item[key][None].to(device) for key in ("image", "mask")}
            with torch.inference_mode():
                pred, _ = module(batch)
            rows, cols = torch.nonzero(item["mask"][0], as_tuple=True)
            crop = pred[0, :, rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1].cpu().numpy()
            for duration, density in zip(module.durations, crop, strict=True):
                folder = run / "predictions" / args.subset / f"{duration}s"
                folder.mkdir(parents=True, exist_ok=True)
                np.save(folder / f"{item['id']}.npy", (density / density.max()).astype(np.float16))
        print(f"{run}: {len(data)} images")


if __name__ == "__main__":
    main()
