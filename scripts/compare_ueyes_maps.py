"""
Compare the published UEyes maps with the positions in the eye tracker logs.

Prints the tables of `docs/ueyes.md`. The maps are compared on the validation and test
images, which do not contribute to the offsets, the fixations on all logs.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from pysaliency.metrics import CC

from uim_models.data import data_dir
from uim_models.evaluate import bootstrap
from uim_models.ueyes import (
    DURATIONS,
    ONSET,
    SCREEN,
    Gaze,
    agreement,
    cells,
    image_path,
    read_logs,
    read_split,
    viewer_maps,
)

HALF = 3  # smallest number of viewers in each half


def distances(logs: pd.DataFrame) -> dict[str, float]:
    """Medians in screen pixels, and shares."""

    def distance(a: pd.DataFrame, b: pd.DataFrame) -> pd.Series:
        return pd.Series(np.hypot(*((a.to_numpy() - b.to_numpy()) * SCREEN).T), logs.index)

    position, sample = logs[["x", "y"]], logs[["sample_x", "sample_y"]]
    following = logs.groupby(["session", "name"])[["x", "y"]].shift(-1)
    previous = logs.groupby("session")[["x", "y"]].shift(1)
    moves = following["x"].notna() & (logs["sample_valid"] == 1)
    first = logs.groupby(["session", "name"]).cumcount() == 0
    early = first & previous["x"].notna() & (logs["onset"] < ONSET)
    own, other = distance(sample, position)[moves], distance(sample, following)[moves]
    return {
        "fixations": len(logs),
        "viewers": logs["viewer"].nunique(),
        "sample to its fixation": own.median(),
        "sample to the next fixation": other.median(),
        "fixation to the next fixation": distance(position, following)[moves].median(),
        "share of samples nearer to the next fixation": (other < own).mean(),
        "share of first fixations before the onset limit": (logs["onset"] < ONSET)[first].mean(),
        "those to the last fixation on the previous screenshot": distance(position, previous)[
            early
        ].median(),
    }


def maps(gaze: Gaze, name: str, duration: int) -> dict[str, float]:
    points = gaze.points(name, duration)
    file, folder = image_path(gaze.root, name).name, gaze.root / "saliency_maps"
    with Image.open(folder / f"fixmaps_{duration}s" / file) as image:
        discs = np.asarray(image.convert("L")) > 127
    height, width = (max(1, n // 2) for n in gaze.grid(name))
    with Image.open(folder / f"heatmaps_{duration}s" / file) as image:
        small = image.convert("L").resize((width, height), Image.Resampling.BOX)
    density = gaze.density(name, points, (height, width))
    viewers = viewer_maps(gaze, name, duration)
    return {
        "disc": discs[cells(points, discs.shape)].mean(),
        "published": CC(density, np.asarray(small, dtype=float)),
        "agreement": agreement(viewers) if len(viewers) >= 2 * HALF else np.nan,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=data_dir() / "ueyes/UEyes_dataset")
    parser.add_argument("--split", type=Path, default=Path("splits/ueyes.csv"))
    parser.add_argument("--offsets", type=Path, default=Path("offsets/ueyes.csv"))
    args = parser.parse_args(argv)
    logs = read_logs(args.data)
    print("| Quantity | Value |\n| --- | --- |")
    for key, value in distances(logs).items():
        print(f"| {key} | {value:.2f} |" if value < 1 else f"| {key} | {value:,.0f} |")
    names = [n for subset in ("val", "test") for n in read_split(args.split, subset)["id"]]
    samples = logs[logs["sample_valid"] == 1]
    samples = samples.assign(x=samples["sample_x"], y=samples["sample_y"])
    variants = {
        "this repository": Gaze(args.data, args.offsets, logs=logs),
        "without the correction of the offset": Gaze(args.data, logs=logs),
        "and with the gaze sample as position": Gaze(args.data, logs=samples),
        "published": Gaze(args.data, published=True, logs=logs),
    }
    header = ["Duration", "Maps", "On a disc", "CC with the published heatmap"]
    header += ["Agreement of viewers", "Difference to the row above", "n"]
    print("\n| " + " | ".join(header) + " |\n| " + " | ".join(["---"] * len(header)) + " |")
    with ThreadPoolExecutor() as pool:
        for duration in DURATIONS:
            above = None
            for label, gaze in variants.items():
                rows = pool.map(lambda name, g=gaze, d=duration: maps(g, name, d), names)
                table = pd.DataFrame(rows)
                values = table["agreement"].to_numpy()
                columns = [
                    f"{duration} s",
                    label,
                    f"{table['disc'].mean():.1%}",
                    f"{table['published'].mean():.3f}",
                    interval(values),
                    "" if above is None else interval(values - above),
                    str(np.isfinite(values).sum()),
                ]
                print("| " + " | ".join(columns) + " |")
                above = values


def interval(values: np.ndarray) -> str:
    result = bootstrap(values)
    return f"{result.mean:.3f} [{result.low:.3f}, {result.high:.3f}]"


if __name__ == "__main__":
    main()
