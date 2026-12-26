# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "scipy>=1.14", "pillow>=11.0"]
# ///
"""Split-half reliability of blurred gaze maps against the number of points per image.

uv run --no-project sample_size.py                      # synthetic, preliminary
uv run --no-project sample_size.py --ueyes PATH         # PATH/fixmaps_{1,3,7}s/
"""

import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

WIDTH, HEIGHT = 1000, 700  # display window of the app
SIGMA = 50  # blur in display pixels (Fosco et al., 2020, Section 3)
SCALE = 10  # maps are computed at 1/SCALE of the display resolution; SIGMA stays at 5 cells
POINTS = [10, 20, 30, 40, 50, 60, 80, 100]
# Split-half CC reported by Fosco et al. (Section 4.1) for 0.5, 3, and 5 s. The synthetic
# model assigns them to 1, 3, and 7 s. ANCHOR_HALF is the middle of the 18 to 22 points per
# group that their supplement reports.
ANCHOR_R = {1: 0.76, 3: 0.68, 7: 0.67}
ANCHOR_HALF = 20

# Trials and planned values used to derive the number of participants (protocol.md).
IMAGES, DURATIONS, PER_SESSION = 900, 3, 90
VALID_POINTS, EXCLUSION = 44, 0.20


def blurred(points):
    """Blurred map from (n, 2) display coordinates."""
    grid = np.zeros((HEIGHT // SCALE, WIDTH // SCALE))
    ix = np.clip((points[:, 0] // SCALE).astype(int), 0, grid.shape[1] - 1)
    iy = np.clip((points[:, 1] // SCALE).astype(int), 0, grid.shape[0] - 1)
    np.add.at(grid, (iy, ix), 1)
    return gaussian_filter(grid, SIGMA / SCALE, mode="constant")


def half_r(sample, n, rng, splits):
    """Mean Pearson CC between the maps of two disjoint groups of n // 2 points."""
    half, out = n // 2, []
    for _ in range(splits):
        points = sample(2 * half, rng)
        a, b = blurred(points[:half]), blurred(points[half:])
        out.append(np.corrcoef(a.ravel(), b.ravel())[0, 1])
    return float(np.mean(out))


def spearman_brown(r):
    return 2 * r / (1 + r)


def mixture(rng, noise):
    """A synthetic image: Gaussian clusters plus a uniform share `noise`."""
    k = rng.integers(3, 9)
    centres = rng.uniform([100, 80], [WIDTH - 100, HEIGHT - 80], size=(k, 2))
    weights = rng.dirichlet(np.ones(k) * 2)

    def sample(n, rng):
        which = rng.choice(k, size=n, p=weights)
        points = centres[which] + rng.normal(0, 40, size=(n, 2))
        uniform = rng.random(n) < noise
        points[uniform] = rng.uniform(0, [WIDTH, HEIGHT], size=(int(uniform.sum()), 2))
        return points

    return sample


def synthetic_images(noise, count, seed=1):
    rng = np.random.default_rng(seed)
    return [mixture(rng, noise) for _ in range(count)]


def calibrate(target):
    """Uniform share at which the half-split CC at ANCHOR_HALF points equals `target`."""
    lo, hi = 0.0, 1.0
    for _ in range(10):
        mid = (lo + hi) / 2
        rng = np.random.default_rng(2)
        images = synthetic_images(mid, 40)
        r = np.mean([half_r(s, 2 * ANCHOR_HALF, rng, 5) for s in images])
        lo, hi = (mid, hi) if r > target else (lo, mid)
    return (lo + hi) / 2


class Pool:
    """Draws fixation points without replacement from one image."""

    def __init__(self, points):
        self.points, self.size = points, len(points)

    def __call__(self, n, rng):
        return self.points[rng.choice(self.size, size=n, replace=False)]


def ueyes_images(folder, count, rng):
    """One sampler per UEyes fixation map."""
    paths = sorted(folder.glob("*.[jp]*g"))  # PNG and JPEG
    if not paths:
        raise SystemExit(f"No images in {folder}")
    for i in rng.permutation(len(paths))[:count]:
        fix = np.asarray(Image.open(paths[i]).convert("L"))
        y, x = np.nonzero(fix > 127)  # JPEG compression adds faint pixels
        if not len(x):
            continue
        fit = min(WIDTH / fix.shape[1], HEIGHT / fix.shape[0])
        yield Pool(np.stack([x, y], axis=1) * fit)


def curve(images, rng, splits):
    """Per n: (mean half CC, mean corrected reliability, number of images used)."""
    rows = {}
    for n in POINTS:
        usable = [s for s in images if getattr(s, "size", math.inf) >= n]
        if usable:
            r = [half_r(s, n, rng, splits) for s in usable]
            rows[n] = (np.mean(r), np.mean([spearman_brown(v) for v in r]), len(usable))
    return rows


def participants(images, valid_points, exclusion=EXCLUSION, per_session=PER_SESSION):
    collected = math.ceil(valid_points / (1 - exclusion))
    return collected, math.ceil(images * DURATIONS * collected / per_session)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ueyes", type=Path, help="folder with fixmaps_{1,3,7}s/")
    parser.add_argument("--images", type=int, default=60, help="images per duration")
    parser.add_argument("--splits", type=int, default=10)
    args = parser.parse_args()
    rng = np.random.default_rng(0)

    source = "UEyes fixation maps" if args.ueyes else "PRELIMINARY: synthetic mixtures"
    print(f"Source: {source}\n")
    print("| duration | points | half-split CC | corrected reliability | images |")
    print("| --- | --- | --- | --- | --- |")
    for duration, target in ANCHOR_R.items():
        if args.ueyes:
            folder = args.ueyes / f"fixmaps_{duration}s"
            images = list(ueyes_images(folder, args.images, rng))
        else:
            images = synthetic_images(calibrate(target), args.images)
        for n, (r, sb, used) in curve(images, rng, args.splits).items():
            print(f"| {duration} s | {n} | {r:.2f} | {sb:.2f} | {used} |")

    print("\n| images | valid points | collected points | participants |")
    print("| --- | --- | --- | --- |")
    for images in (300, IMAGES):
        for valid in (30, VALID_POINTS, 60):
            collected, people = participants(images, valid)
            print(f"| {images} | {valid} | {collected} | {people} |")


if __name__ == "__main__":
    main()
