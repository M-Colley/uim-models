"""
Adapt the maps of a model that was trained on other data to UEyes.

The adapted map is `(blur(map) + floor)^exponent * prior^weight`. The prior is the mean
training map of the category. The script chooses the settings with the highest mean CC on
the validation images, separately for each duration. It reads
`<folder>/{val,test}/<duration>s/<id>.npy` and writes the adapted maps of the test images to
`<folder>_adapted/test/<duration>s/<id>.npy`.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from uim_models.data import data_dir
from uim_models.evaluate import resize
from uim_models.ueyes import DURATIONS, Gaze, category_means, read_split

BLURS = (0, 20, 40, 60, 80, 120)  # standard deviation in screen pixels
FLOORS = (0, 0.01, 0.1, 0.3, 1, 3)  # share of the maximum
EXPONENTS = (0.5, 0.75, 1, 1.5, 2, 3, 5, 8, 12)
WEIGHTS = (0, 0.25, 0.5, 0.75, 1, 1.25)
SETTINGS = np.array(list(product(FLOORS, EXPONENTS, WEIGHTS)))
COARSE = 5  # The search uses every fifth cell of `Gaze.grid` in both directions.


def adapt(saliency: np.ndarray, prior: np.ndarray, settings: np.ndarray) -> np.ndarray:
    """One flat map with maximum 1 for each row `floor, exponent, weight` of `settings`."""
    floor, exponent, weight = settings.T[:, :, None]
    share = saliency.ravel() / saliency.max()
    logs = exponent * np.log((share + floor).clip(1e-9))
    logs += weight * np.log(prior.ravel().clip(1e-9))
    return np.exp(logs - logs.max(axis=1, keepdims=True))


def correlations(maps: np.ndarray, target: np.ndarray) -> np.ndarray:
    """CC of each flat map with the target."""
    maps, target = maps - maps.mean(axis=1, keepdims=True), target.ravel() - target.mean()
    return maps @ target / (np.linalg.norm(maps, axis=1) * np.linalg.norm(target))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path, metavar="FOLDER")
    parser.add_argument("--data", type=Path, default=data_dir() / "ueyes/UEyes_dataset")
    parser.add_argument("--split", type=Path, default=Path("splits/ueyes.csv"))
    parser.add_argument("--offsets", type=Path, default=Path("offsets/ueyes.csv"))
    args = parser.parse_args(argv)
    gaze = Gaze(args.data, args.offsets)
    train, val, test = (read_split(args.split, subset) for subset in ("train", "val", "test"))
    print("| Map | Duration | Blur | Floor | Exponent | Weight | CC before | CC after |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for duration in DURATIONS:
        priors = category_means(gaze, train, duration)
        for folder in args.folders:

            def load(subset: str, name: str, d: int = duration, f: Path = folder) -> np.ndarray:
                return np.load(f / subset / f"{d}s" / f"{name}.npy")

            def search(name: str, category: str, d=duration, p=priors, load=load) -> np.ndarray:
                height, width = (max(1, n // COARSE) for n in gaze.grid(name))
                target = gaze.density(name, gaze.points(name, d), (height, width))
                saliency = resize(load("val", name), (height, width)).clip(0)
                prior, cell = resize(p[category], (height, width)), 4 * COARSE
                maps = [gaussian_filter(saliency, blur / cell) for blur in BLURS]
                before = correlations(saliency.reshape(1, -1), target)
                after = [correlations(adapt(m, prior, SETTINGS), target) for m in maps]
                return np.concatenate([before, *after])

            with ThreadPoolExecutor(8) as pool:
                before, *after = np.mean(list(pool.map(search, val["id"], val["category"])), axis=0)
            best = int(np.argmax(after))
            blur, chosen = BLURS[best // len(SETTINGS)], SETTINGS[best % len(SETTINGS)]
            row = [folder.name, f"{duration} s", blur, *(f"{value:g}" for value in chosen)]
            row += [f"{before:.3f}", f"{after[best]:.3f}"]
            print("| " + " | ".join(map(str, row)) + " |", flush=True)
            out = folder.with_name(f"{folder.name}_adapted") / "test" / f"{duration}s"
            out.mkdir(parents=True, exist_ok=True)
            for name, category in zip(test["id"], test["category"], strict=True):
                shape = gaze.grid(name)
                saliency = gaussian_filter(resize(load("test", name), shape).clip(0), blur / 4)
                adapted = adapt(saliency, resize(priors[category], shape), chosen[None])
                np.save(out / f"{name}.npy", adapted.reshape(shape).astype(np.float32))


if __name__ == "__main__":
    main()
