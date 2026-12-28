"""
Compare prediction folders with two baselines without image content.

`center_bias` is a centered Gaussian. `category_mean` is the mean training map of the
category of the image. `noise_ceiling` is the expected CC of a perfect model, which the
disagreement between viewers limits.

A folder holds `<duration>s/<id>.npy` maps that cover the screenshot at any resolution.
Folders with the same name are seeds of one model, and their scores are averaged. Without
folders, only the baselines are scored. Prints the scores over all images. `results.csv`
and `results.md` also hold the scores of each category.
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from uim_models.data import data_dir
from uim_models.evaluate import MEASURES, center_bias, compare, markdown, per_image_scores
from uim_models.ueyes import (
    DURATIONS,
    Gaze,
    agreement,
    category_means,
    fixation_map,
    read_split,
    viewer_maps,
)

CENTER, MEAN = "center_bias", "category_mean"


def resize(array: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    image = Image.fromarray(np.asarray(array, dtype=np.float32))
    return np.asarray(image.resize(shape[::-1], Image.Resampling.BILINEAR))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="*", metavar="NAME=FOLDER")
    parser.add_argument("--data", type=Path, default=data_dir() / "ueyes/UEyes_dataset")
    parser.add_argument("--split", type=Path, default=Path("splits/ueyes.csv"))
    parser.add_argument("--subset", choices=["val", "test"], default="test")
    parser.add_argument("--reference", default=MEAN, help="name for the paired differences")
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--offsets", type=Path, default=Path("offsets/ueyes.csv"))
    kinds = ["corrected", "recorded", "published"]
    parser.add_argument("--maps", choices=kinds, default=kinds[0], help="see docs/ueyes.md")
    parser.add_argument("--resamples", type=int, default=10_000, help="bootstrap resamples")
    args = parser.parse_args(argv)
    folders: dict[str, list[Path]] = {}
    for name, folder in (f.split("=", 1) for f in args.folders):
        folders.setdefault(name, []).append(Path(folder))
    if args.reference not in (*folders, CENTER, MEAN):
        parser.error(f"unknown reference {args.reference!r}")
    images, train = read_split(args.split, args.subset), read_split(args.split, "train")
    offsets = args.offsets if args.maps == "corrected" else None
    gaze = Gaze(args.data, offsets, published=args.maps == "published")
    shapes = [gaze.grid(name) for name in images["id"]]
    seeds: dict[tuple[str, int], list[dict[str, np.ndarray]]] = {}
    halves: dict[int, np.ndarray] = {}
    for duration in DURATIONS:
        runs = [(name, folder / f"{duration}s") for name in folders for folder in folders[name]]
        runs = [(name, folder) for name, folder in runs if folder.is_dir()]
        if folders and not runs:
            continue
        points = [gaze.points(name, duration) for name in images["id"]]
        densities = [gaze.density(*a) for a in zip(images["id"], points, shapes, strict=True)]
        fixations = [fixation_map(*a) for a in zip(points, shapes, strict=True)]
        means = category_means(gaze, train, duration)
        maps = [
            (CENTER, [center_bias(shape) for shape in shapes]),
            (MEAN, [means[category] for category in images["category"]]),
            *(
                (name, [np.load(folder / f"{i}.npy") for i in images["id"]])
                for name, folder in runs
            ),
        ]
        for name, arrays in maps:
            predictions = [resize(*a) for a in zip(arrays, shapes, strict=True)]
            seeds.setdefault((name, duration), []).append(
                per_image_scores(predictions, densities, fixations)
            )
        halves[duration] = np.array(
            [agreement(viewer_maps(gaze, name, duration)) for name in images["id"]]
        )
    if not seeds:
        parser.error("no <duration>s directory in any folder")
    scores = {
        key: {m: np.stack([s[m] for s in runs]) for m in MEASURES} for key, runs in seeds.items()
    }
    categories = images["category"].to_numpy()
    table = compare(scores, halves, categories, args.reference, args.resamples)
    args.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out / "results.csv", index=False)
    (args.out / "results.md").write_text(markdown(table, args.reference), encoding="utf-8")
    print(markdown(table[table["category"] == "all"], args.reference))


if __name__ == "__main__":
    main()
