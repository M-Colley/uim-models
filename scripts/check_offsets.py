"""
Vertical shift with which the maps of a model fit the gaze maps best.

A model that was trained on other data needs no shift if the gaze positions are right.
Prints the shift for the recorded and for the corrected positions, with 95 % bootstrap
intervals over images. A folder holds `<duration>s/<id>.npy` maps, as in `evaluate.py`.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from uim_models.data import data_dir
from uim_models.evaluate import resize
from uim_models.ueyes import DURATIONS, Gaze, read_split

SHIFTS = np.arange(-96, 97, 8)  # screen pixels; a positive shift moves the map of the model down
CELL = 8  # screen pixels


def correlations(gaze: Gaze, path: Path, duration: int) -> list[float]:
    """CC after each shift, over the rows that both maps cover."""
    height, width = (max(1, n * 4 // CELL) for n in gaze.grid(path.stem))
    target = gaze.density(path.stem, gaze.points(path.stem, duration), (height, width))
    model, values = resize(np.load(path), (height, width)), []
    for rows in SHIFTS // CELL:
        moved = model[max(0, -rows) : height - max(0, rows)]
        covered = target[max(0, rows) : height - max(0, -rows)]
        values.append(np.corrcoef(moved.ravel(), covered.ravel())[0, 1])
    return values


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", metavar="NAME=FOLDER")
    parser.add_argument("--duration", type=int, choices=DURATIONS, default=max(DURATIONS))
    parser.add_argument("--data", type=Path, default=data_dir() / "ueyes/UEyes_dataset")
    parser.add_argument("--split", type=Path, default=Path("splits/ueyes.csv"))
    parser.add_argument("--offsets", type=Path, default=Path("offsets/ueyes.csv"))
    parser.add_argument("--subset", choices=["val", "test"], default="val")
    args = parser.parse_args(argv)
    names, seconds = read_split(args.split, args.subset)["id"], args.duration
    versions = {"recorded": Gaze(args.data), "corrected": Gaze(args.data, args.offsets)}
    draws = np.random.default_rng(0).integers(len(names), size=(1000, len(names)))
    print("Model | Positions | Best shift in pixels | CC with this shift | CC without a shift")
    print("--- | --- | --- | --- | ---")
    for model, folder in (argument.split("=", 1) for argument in args.folders):
        paths = [Path(folder) / f"{seconds}s" / f"{name}.npy" for name in names]
        for version, gaze in versions.items():
            with ThreadPoolExecutor(8) as pool:
                curves = np.array(
                    list(pool.map(lambda path, g=gaze: correlations(g, path, seconds), paths))
                )
            mean = curves.mean(axis=0)
            best = SHIFTS[[curves[rows].mean(axis=0).argmax() for rows in draws]]
            low, high = np.percentile(best, [2.5, 97.5])
            shift = f"{SHIFTS[mean.argmax()]} [{low:.0f}, {high:.0f}]"
            zero = mean[SHIFTS == 0].item()
            print(f"{model} | {version} | {shift} | {mean.max():.3f} | {zero:.3f}")


if __name__ == "__main__":
    main()
