"""
Write `<run>/predictions/<duration>s/<id>.npy` for the test images.

Each map has the size of the original heatmap and is float16 with maximum 1.
A density would underflow float16 at screenshot sizes. All measures in
`evaluate.py` ignore the scale.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from uim_models.training import load_run
from uim_models.ueyes import UEyes, letterbox, map_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args(argv)
    module = load_run(args.run)
    config = module.config
    device = "cuda" if torch.cuda.is_available() else "cpu"
    module.to(device)
    data = UEyes(Path(config["data"]), Path(config["split"]), "test", config["size"])
    for index in range(len(data)):
        item = data[index]
        with torch.inference_mode():
            pred, _ = module.model(item["image"][None].to(device), item["mask"][None].to(device))
        rows, cols = torch.nonzero(item["mask"][0], as_tuple=True)
        for duration, density in zip(module.durations, pred[0].cpu(), strict=True):
            with Image.open(map_path(data.root, "heatmaps", duration, item["id"])) as heatmap:
                width, height = heatmap.size
            top, left, h, w = letterbox(height, width, config["size"])
            # The mask follows the image size, the output the heatmap size.
            if abs(top - int(rows[0])) > 1 or abs(left - int(cols[0])) > 1:
                raise ValueError(f"{item['id']}: image and heatmap differ in aspect ratio")
            crop = density[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
            full = F.interpolate(crop[None, None], size=(height, width), mode="bilinear")[0, 0]
            path = args.run / "predictions" / f"{duration}s" / f"{item['id']}.npy"
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, (full / full.max()).numpy().astype(np.float16))
    print(f"{args.run}: {len(data)} test images")


if __name__ == "__main__":
    main()
