"""
Compare prediction folders on the test images with two baselines without image content.

`center_bias` is a centered Gaussian. `category_mean` is the mean training map of the
category of the image.

A folder holds `<duration>s/<id>.npy` maps that cover the screenshot at any resolution.
Without folders, only the baselines are scored. Writes `results.csv` and `results.md`.
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from uim_models.data import data_dir
from uim_models.evaluate import center_bias, compare, markdown, per_image_scores
from uim_models.ueyes import DURATIONS, Gaze, category_means, fixation_map, read_split

CENTER, MEAN = "center_bias", "category_mean"


def resize(array: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    image = Image.fromarray(np.asarray(array, dtype=np.float32))
    return np.asarray(image.resize(shape[::-1], Image.Resampling.BILINEAR))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="*", metavar="NAME=FOLDER")
    parser.add_argument("--data", type=Path, default=data_dir() / "ueyes/UEyes_dataset")
    parser.add_argument("--split", type=Path, default=Path("splits/ueyes.csv"))
    parser.add_argument("--reference", default=MEAN, help="name for the paired differences")
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--published", action="store_true", help="use the published maps")
    parser.add_argument("--resamples", type=int, default=10_000, help="bootstrap resamples")
    args = parser.parse_args(argv)
    folders = {name: Path(folder) for name, folder in (f.split("=", 1) for f in args.folders)}
    if args.reference not in (*folders, CENTER, MEAN):
        parser.error(f"unknown reference {args.reference!r}")
    test, train = read_split(args.split, "test"), read_split(args.split, "train")
    gaze = Gaze(args.data, args.published)
    shapes = [gaze.grid(name) for name in test["id"]]
    scores = {}
    for duration in DURATIONS:
        present = {name: folder / f"{duration}s" for name, folder in folders.items()}
        present = {name: folder for name, folder in present.items() if folder.is_dir()}
        if folders and not present:
            continue
        points = [gaze.points(name, duration) for name in test["id"]]
        densities = [gaze.density(*a) for a in zip(test["id"], points, shapes, strict=True)]
        fixations = [fixation_map(*a) for a in zip(points, shapes, strict=True)]
        means = category_means(gaze, train, duration)
        maps = {
            CENTER: [center_bias(shape) for shape in shapes],
            MEAN: [means[category] for category in test["category"]],
        }
        for name, folder in present.items():
            maps[name] = [np.load(folder / f"{i}.npy") for i in test["id"]]
        for name, arrays in maps.items():
            predictions = [resize(*a) for a in zip(arrays, shapes, strict=True)]
            scores[name, duration] = per_image_scores(predictions, densities, fixations)
    if not scores:
        parser.error("no <duration>s directory in any folder")
    table = compare(scores, test["category"].to_numpy(), args.reference, args.resamples)
    args.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out / "results.csv", index=False)
    (args.out / "results.md").write_text(markdown(table, args.reference), encoding="utf-8")


if __name__ == "__main__":
    main()
