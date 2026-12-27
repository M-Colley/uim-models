"""
Write the maps of m9 and m30 of UIM to `<out>/<metric>/<duration>s/<id>.npy`.

Both are baselines for research. UIM downloads their weights from the AIM repository.
m9 predicts one map, which is written for each duration. m30 predicts maps for 0.5 s, 3 s,
and 5 s, and only the 3 s map has a counterpart in UEyes. Run it with UIM 3.3.0:

uv run --with "user-interface-metrics @ git+https://github.com/M-Colley/user-interface-metrics@v3.3.0"
    --with pyfive python scripts/predict_uim.py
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


def umsi(image: Image.Image) -> np.ndarray:
    prediction = predict_umsi(M9._preprocess_images([image]))
    return M9._postprocess_predictions([image], [prediction])[0]


def mdeam(image: Image.Image) -> np.ndarray:
    box = letterbox(*image.size)
    prediction = predict_mdeam(model_input(image, box))
    return map_to_screenshot(prediction[0, 1, :, :, 0], box, *image.size)  # 0.5 s, 3 s, 5 s


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=data_dir() / "ueyes/UEyes_dataset")
    parser.add_argument("--split", type=Path, default=Path("splits/ueyes.csv"))
    parser.add_argument("--subset", choices=["val", "test"], default="test")
    parser.add_argument("--out", type=Path, default=Path("runs/uim"))
    args = parser.parse_args(argv)
    names = read_split(args.split, args.subset)["id"]
    for metric, predict, durations in (("m9", umsi, DURATIONS), ("m30", mdeam, (3,))):
        for name in names:
            array = Image.fromarray(predict(load_image(args.data, name)).astype(np.float32))
            array.thumbnail((SIZE, SIZE), Image.Resampling.BILINEAR)
            for duration in durations:
                folder = args.out / metric / args.subset / f"{duration}s"
                folder.mkdir(parents=True, exist_ok=True)
                np.save(folder / f"{name}.npy", np.asarray(array))
        print(f"{metric}: {len(names)} images")


if __name__ == "__main__":
    main()
