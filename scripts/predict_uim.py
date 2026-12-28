"""
Write the maps of m9 and m30 of UIM to `<out>/<map>/<subset>/<duration>s/<id>.npy`.

Both are baselines for research. UIM downloads their weights from the AIM repository on
the first use. m9 predicts one map. m30 predicts three maps, which cover 0 to 0.5 s, 0.5 to
3 s, and 3 to 5 s according to its paper (Wang et al., 2023, arXiv 2112.02340). Each map is
written for all durations of UEyes, so `evaluate.py` can score every combination.

The group `uim` installs both metrics: uv sync --extra cu132 --group dev --group uim
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from uim.metrics.m9.m9_umsi import Metric as M9
from uim.metrics.m9.umsi_model import predict_umsi
from uim.metrics.m30.m30_mdeam import letterbox, map_to_screenshot, model_input
from uim.metrics.m30.multiduration_models import predict_mdeam

from uim_models.data import data_dir
from uim_models.ueyes import DURATIONS, SIZE, load_image, read_split


def predict(image: Image.Image) -> dict[str, np.ndarray]:
    """The maps of both metrics at the size of the screenshot."""
    umsi = M9._postprocess_predictions([image], [predict_umsi(M9._preprocess_images([image]))])
    box = letterbox(*image.size)
    mdeam = predict_mdeam(model_input(image, box))[0, ..., 0]
    names = ("m30_0.5s", "m30_3s", "m30_5s")
    maps = [map_to_screenshot(saliency, box, *image.size) for saliency in mdeam]
    return {"m9": umsi[0], **dict(zip(names, maps, strict=True))}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=data_dir() / "ueyes/UEyes_dataset")
    parser.add_argument("--split", type=Path, default=Path("splits/ueyes.csv"))
    parser.add_argument("--subset", choices=["val", "test"], default="test")
    parser.add_argument("--out", type=Path, default=Path("runs/uim"))
    args = parser.parse_args(argv)
    names = read_split(args.split, args.subset)["id"]
    for name in names:
        for metric, saliency in predict(load_image(args.data, name)).items():
            array = Image.fromarray(saliency.astype(np.float32))
            array.thumbnail((SIZE, SIZE), Image.Resampling.BILINEAR)
            for duration in DURATIONS:
                folder = args.out / metric / args.subset / f"{duration}s"
                folder.mkdir(parents=True, exist_ok=True)
                np.save(folder / f"{name}.npy", np.asarray(array))
    print(f"{args.out}: {len(names)} images")


if __name__ == "__main__":
    main()
