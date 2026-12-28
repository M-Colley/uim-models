# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "pandas>=2.2", "pillow>=11.0", "scipy>=1.14"]
# ///
"""Reliability of attention maps against the number of points, estimated from UEyes fixations.

uv run --no-project sample_size.py PATH   # PATH is the extracted `UEyes_dataset` directory

The recorded positions of UEyes lie above the content that the viewers looked at. The script
moves the fixations of each viewer by the shift in `offsets/ueyes.csv` of this repository.

A CodeCharts point shows where a participant looks when the image disappears. UEyes offers two
substitutes: all fixations within the duration, and the fixations of its last second. The two
halves of a split contain different viewers, as in the analysis of H1.
"""

import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.stats import norm

WINDOW = np.array([1000, 700])  # display window of the app
SCREEN = np.array([1920, 1200])  # screen of UEyes
ONSET = 0.02  # seconds; earlier fixations started on the previous screenshot
SIGMA = 50  # blur in display pixels (Fosco et al., 2020, Section 3)
SCALE = 10  # maps are computed at 1/SCALE of the display resolution
DURATIONS = [1, 3, 7]  # seconds
FIXATIONS = {"all": 7, "last second": 1}  # seconds before the end of the duration
MEASURED = 20  # points; most images have enough fixations
POINTS = [22, 30, 44, 66, 100]
CRITERION = 0.80  # H1
SPLITS = 20

IMAGES = 900  # protocol.md
OFFSETS = Path(__file__).parents[2] / "offsets" / "ueyes.csv"


def read_images(root, offsets, count):
    """Per image: shape of its map, and position on the map, onset, and viewer of fixations."""
    columns = ["MEDIA_NAME", "FPOGX", "FPOGY", "FPOGS"]
    logs = pd.concat(
        pd.read_csv(path, usecols=columns).assign(viewer=path.name.split("_")[1])
        for path in sorted((root / "eyetracker_logs").glob("*_fixations.csv"))
    )
    logs = logs[logs["FPOGS"] >= ONSET]
    shifts = pd.read_csv(offsets, index_col="viewer").loc[logs["viewer"], ["dx", "dy"]]
    logs[["FPOGX", "FPOGY"]] += shifts.to_numpy() / SCREEN
    names = pd.Series(sorted(logs["MEDIA_NAME"].unique())).sample(count, random_state=0)
    images = []
    for name, rows in logs[logs["MEDIA_NAME"].isin(set(names))].groupby("MEDIA_NAME"):
        with Image.open(root / "images" / name) as image:
            size = np.array(image.size)
        shape = size * (WINDOW / size).min() / SCALE
        from_center = (rows[["FPOGX", "FPOGY"]].to_numpy() - 0.5) * SCREEN / (SCREEN / size).min()
        points = (from_center / size + 0.5) * shape
        inside = ((points >= 0) & (points < shape)).all(axis=1)
        viewers = np.unique(rows["viewer"], return_inverse=True)[1]
        shape = np.ceil(shape).astype(int)
        images.append((shape, points[inside], rows["FPOGS"].to_numpy()[inside], viewers[inside]))
    return images


def blurred(points, shape):
    grid = np.zeros(shape)
    np.add.at(grid, tuple(points.astype(int).T), 1)
    return gaussian_filter(grid, SIGMA / SCALE, mode="constant").ravel()


def split_viewers(viewers, rng):
    """True for the fixations of a random half of the viewers."""
    order = rng.permutation(viewers.max() + 1)
    return np.isin(viewers, order[: len(order) // 2])


def split_half(image, duration, seconds, n):
    """Mean correlation between two maps with n / 2 points from different viewers, or None."""
    shape, points, onsets, viewers = image
    keep, rng = (onsets < duration) & (onsets >= duration - seconds), np.random.default_rng(0)
    points, viewers = points[keep], viewers[keep]
    if len(points) < n:
        return None
    values = []
    for _ in range(SPLITS):
        first = split_viewers(viewers, rng)
        pools = np.flatnonzero(first), np.flatnonzero(~first)
        if min(map(len, pools)) >= n // 2:
            maps = [blurred(points[rng.choice(p, n // 2, replace=False)], shape) for p in pools]
            values.append(np.corrcoef(*maps)[0, 1])
    return np.mean(values) if values else None


def duration_effect(image, half=MEASURED // 2):
    """Per pair of durations: correlation within minus correlation between durations, or None."""
    shape, points, onsets, viewers = image
    rng, values = np.random.default_rng(0), []
    for _ in range(SPLITS):
        first = split_viewers(viewers, rng)
        pools = [
            np.flatnonzero((onsets < d) & (first == s)) for s in (True, False) for d in DURATIONS
        ]
        if min(map(len, pools)) < half:
            continue
        maps = [blurred(points[rng.choice(p, half, replace=False)], shape) for p in pools]
        r = np.corrcoef(maps)[: len(DURATIONS), len(DURATIONS) :]
        values.append([(r[a, a] + r[b, b] - r[a, b] - r[b, a]) / 2 for a, b in PAIRS])
    return np.mean(values, axis=0) if values else None


PAIRS = [(0, 1), (1, 2), (0, 2)]  # indices into DURATIONS


def spearman_brown(r, factor):
    return factor * r / (1 + (factor - 1) * r)


def reliability(r, measured, n):
    """Mean reliability with n points, from the split-half values of maps with `measured` points."""
    return spearman_brown(np.clip(r, 0, None), 2 * n / measured).mean()


def row(*cells):
    print("| " + " | ".join(str(c) for c in cells) + " |")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("ueyes", type=Path)
    parser.add_argument("--images", type=int, default=400)
    parser.add_argument("--offsets", type=Path, default=OFFSETS, help="shift of each viewer")
    args = parser.parse_args()
    images = read_images(args.ueyes, args.offsets, args.images)

    with ProcessPoolExecutor() as pool:

        def over_images(function):
            results = pool.map(function, images, chunksize=20)
            return np.array([value for value in results if value is not None])

        row("Duration", "Fixations", *POINTS, f"Points for {CRITERION:.2f}", "Images")
        row(*["---"] * (len(POINTS) + 4))
        for duration in DURATIONS:
            for label, seconds in FIXATIONS.items():
                r = over_images(partial(split_half, duration=duration, seconds=seconds, n=MEASURED))
                values = [f"{reliability(r, MEASURED, n):.2f}" for n in POINTS]
                needed = next(n for n in range(2, 1000) if reliability(r, MEASURED, n) >= CRITERION)
                row(f"{duration} s", label, *values, needed, len(r))

        print("\nCheck of the extrapolation: 7 s, all fixations, same images\n")
        row("Points", "Extrapolated", "Measured", "Images")
        row(*["---"] * 4)
        for n in POINTS[1:]:
            pairs = [partial(split_half, duration=7, seconds=7, n=k) for k in (MEASURED, n)]
            pairs = [list(pool.map(function, images, chunksize=20)) for function in pairs]
            r = np.array([pair for pair in zip(*pairs, strict=True) if None not in pair]).T
            row(
                n,
                f"{reliability(r[0], MEASURED, n):.3f}",
                f"{reliability(r[1], n, n):.3f}",
                r.shape[1],
            )

        effects = over_images(duration_effect)

    z = norm.ppf(1 - 0.05 / len(PAIRS) / 2) + norm.ppf(0.9)
    print()
    row("Pair", "Mean difference", "SD", f"Detectable with {IMAGES} images", "Images")
    row(*["---"] * 5)
    for (a, b), values in zip(PAIRS, effects.T, strict=True):
        sd = values.std(ddof=1)
        found = z * sd / math.sqrt(IMAGES)
        pair = f"{DURATIONS[a]} s and {DURATIONS[b]} s"
        row(pair, f"{values.mean():.3f}", f"{sd:.3f}", f"{found:.3f}", len(values))


if __name__ == "__main__":
    main()
