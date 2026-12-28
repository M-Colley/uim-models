"""
Score maps on every image. `compare.py` computes means and intervals from the result.

A folder holds `<duration>s/<id>.npy` maps that cover the screenshot at any resolution.
Folders with the same name are seeds of one model. The output has one row per model, seed,
duration, and image. It includes two baselines without image content: `center_bias` is a
centered Gaussian, and `category_mean` is the mean training map of the category. Rows of
`viewer_halves` hold the agreement between two halves of the viewers as CC.
"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from uim_models.data import data_dir
from uim_models.evaluate import center_bias, per_image_scores, resize
from uim_models.summary import MEASURES, VIEWERS
from uim_models.ueyes import (
    DURATIONS,
    Gaze,
    agreement,
    category_means,
    fixation_map,
    read_split,
    viewer_maps,
)

COLUMNS = ["model", "seed", "duration", "id", "category", *MEASURES]


def score(
    gaze: Gaze, images: pd.DataFrame, duration: int, maps: list[tuple[str, int, list[np.ndarray]]]
) -> list[pd.DataFrame]:
    """One table per entry of `maps`, which are `(model, seed, one array per image)`."""
    shapes = [gaze.grid(name) for name in images["id"]]
    points = [gaze.points(name, duration) for name in images["id"]]
    densities = [gaze.density(*a) for a in zip(images["id"], points, shapes, strict=True)]
    fixations = [fixation_map(*a) for a in zip(points, shapes, strict=True)]

    def table(entry: tuple[str, int, list[np.ndarray]]) -> pd.DataFrame:
        model, seed, arrays = entry
        resized = [resize(*a) for a in zip(arrays, shapes, strict=True)]
        scores = per_image_scores(resized, densities, fixations)
        return images.assign(model=model, seed=seed, duration=duration, **scores)

    with ThreadPoolExecutor(4) as pool:
        return list(pool.map(table, maps))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="*", metavar="NAME=FOLDER")
    parser.add_argument("--data", type=Path, default=data_dir() / "ueyes/UEyes_dataset")
    parser.add_argument("--split", type=Path, default=Path("splits/ueyes.csv"))
    parser.add_argument("--subset", choices=["val", "test"], default="test")
    parser.add_argument("--offsets", type=Path, default=Path("offsets/ueyes.csv"))
    kinds = ["corrected", "recorded", "published"]
    parser.add_argument("--maps", choices=kinds, default=kinds[0], help="see docs/ueyes.md")
    parser.add_argument("--out", type=Path, default=Path("results/scores.csv"))
    args = parser.parse_args(argv)
    seeds, folders = Counter(), []
    for name, folder in (argument.split("=", 1) for argument in args.folders):
        seeds[name] += 1
        folders.append((name, seeds[name], Path(folder)))
    images, train = read_split(args.split, args.subset), read_split(args.split, "train")
    images = images[["id", "category"]]
    offsets = args.offsets if args.maps == "corrected" else None
    gaze = Gaze(args.data, offsets, published=args.maps == "published")
    tables = []
    for duration in DURATIONS:
        runs = [(name, seed, folder / f"{duration}s") for name, seed, folder in folders]
        runs = [run for run in runs if run[-1].is_dir()]
        if folders and not runs:
            continue
        means = category_means(gaze, train, duration)
        maps = [
            ("center_bias", 1, [center_bias(gaze.grid(name)) for name in images["id"]]),
            ("category_mean", 1, [means[category] for category in images["category"]]),
        ]
        for name, seed, folder in runs:
            maps.append((name, seed, [np.load(folder / f"{i}.npy") for i in images["id"]]))
        tables += score(gaze, images, duration, maps)
        halves = [agreement(viewer_maps(gaze, name, duration)) for name in images["id"]]
        tables.append(images.assign(model=VIEWERS, seed=1, duration=duration, CC=halves))
    if not tables:
        parser.error("no <duration>s directory in any folder")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    scores = pd.concat(tables)[COLUMNS]
    scores.to_csv(args.out, index=False, float_format="%.4f", lineterminator="\n")
    print(f"{args.out}: {len(scores)} rows")


if __name__ == "__main__":
    main()
