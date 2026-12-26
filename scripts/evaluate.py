"""
Compare prediction folders on the test images with two baselines without image content.

`center_bias` is a centered Gaussian. `category_mean` is the mean training map of the
category of the image.

A folder holds `<duration>s/<id>.npy` maps at the size of the original heatmap.
Writes `results.csv` and `results.md`.
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from uim_models.evaluate import center_bias, compare, markdown, per_image_scores
from uim_models.ueyes import (
    DURATIONS,
    category_means,
    load_fixations,
    load_heatmap,
    read_split,
)

CENTER, MEAN = "center_bias", "category_mean"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", metavar="NAME=FOLDER")
    parser.add_argument("--data", type=Path, required=True, help="UEyes_dataset directory")
    parser.add_argument("--split", type=Path, required=True, help="split CSV of the training")
    parser.add_argument("--reference", default=MEAN, help="name for the paired differences")
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--resamples", type=int, default=10_000, help="bootstrap resamples")
    args = parser.parse_args(argv)
    folders = {name: Path(folder) for name, folder in (f.split("=", 1) for f in args.folders)}
    if args.reference not in (*folders, CENTER, MEAN):
        parser.error(f"unknown reference {args.reference!r}")
    test, train = read_split(args.split, "test"), read_split(args.split, "train")
    scores = {}
    for duration in DURATIONS:
        present = {name: folder / f"{duration}s" for name, folder in folders.items()}
        present = {name: folder for name, folder in present.items() if folder.is_dir()}
        if not present:
            continue
        densities = [load_heatmap(args.data, i, duration) for i in test["id"]]
        fixations = [load_fixations(args.data, i, duration) for i in test["id"]]
        cache: dict = {}
        for d in densities:
            if d.shape not in cache:
                cache[d.shape] = center_bias(d.shape).astype(np.float32)
        predictions = [cache[d.shape] for d in densities]
        scores[CENTER, duration] = per_image_scores(predictions, densities, fixations)
        means = category_means(args.data, train, duration)
        predictions = [
            np.asarray(Image.fromarray(means[c]).resize(d.shape[::-1], Image.Resampling.BILINEAR))
            for c, d in zip(test["category"], densities, strict=True)
        ]
        scores[MEAN, duration] = per_image_scores(predictions, densities, fixations)
        for name, folder in present.items():
            predictions = [np.load(folder / f"{i}.npy").astype(np.float32) for i in test["id"]]
            scores[name, duration] = per_image_scores(predictions, densities, fixations)
    if not scores:
        parser.error("no <duration>s directory in any folder")
    table = compare(scores, test["category"].to_numpy(), args.reference, args.resamples)
    args.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out / "results.csv", index=False)
    (args.out / "results.md").write_text(markdown(table, args.reference), encoding="utf-8")


if __name__ == "__main__":
    main()
