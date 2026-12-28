"""
Compare the noise ceiling with the measured CC on screenshots with many viewers.

Draws as many viewers as saw a test image and predicts the noise ceiling from their
agreement. The measured value is the CC between their map and the map of the remaining
viewers, corrected for the noise of the second map.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from uim_models.data import data_dir
from uim_models.evaluate import Interval, noise_ceiling
from uim_models.ueyes import DURATIONS, Gaze, agreement, viewer_maps

SIZES = (4, 8, 9)
VIEWERS = 22


def draw(maps: np.ndarray, size: int, draws: int = 6) -> np.ndarray:
    """Agreement of the drawn viewers, CC with the others, and agreement of the others."""
    rng, rows = np.random.default_rng(0), []
    for _ in range(draws):
        order = rng.permutation(len(maps))
        few, others = maps[order[:size]], maps[order[size:]]
        both = few.sum(axis=0), others.sum(axis=0)
        cc = np.corrcoef(both)[0, 1] if all(part.any() for part in both) else np.nan
        rows.append((agreement(few), cc, agreement(others)))
    return np.nanmean(rows, axis=0)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=data_dir() / "ueyes/UEyes_dataset")
    parser.add_argument("--offsets", type=Path, default=Path("offsets/ueyes.csv"))
    args = parser.parse_args(argv)
    gaze = Gaze(args.data, args.offsets)
    names = [name for name in gaze.names if len(gaze.viewers(name)) >= VIEWERS]
    print(f"{len(names)} screenshots with at least {VIEWERS} viewers\n")
    print("| Duration | Viewers | Predicted | Measured |\n| --- | --- | --- | --- |")
    with ThreadPoolExecutor(8) as pool:
        for duration in DURATIONS:
            maps = list(pool.map(lambda name, d=duration: viewer_maps(gaze, name, d), names))
            for size in SIZES:
                rows = list(pool.map(lambda m, n=size: draw(m, n), maps))
                few, cc, others = np.nanmean(rows, axis=0)
                predicted, noise = (noise_ceiling(Interval(r, r, r)).mean for r in (few, others))
                print(f"| {duration} s | {size} | {predicted:.3f} | {cc / noise:.3f} |")


if __name__ == "__main__":
    main()
