"""
Offset between the recorded gaze positions of a viewer and the content of the screenshots.

People look at content such as text, icons, and faces, which has stronger edges than its
surroundings. The offset is the shift that moves the fixations of a viewer to the strongest
edges on average. `docs/ueyes.md` describes the checks of this estimate.
"""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter

from uim_models.ueyes import DURATIONS, Gaze, edge_strength, load_image, shown_size, viewer_maps

SHIFTS = np.arange(-160, 161, 8)  # screen pixels, in both directions
BANDS = (0.1, 0.2, 0.4, 0.6, 0.8)  # limits of the vertical positions, 0 is the top


def edge_contrast(gaze: Gaze, name: str) -> dict[str, np.ndarray]:
    """Edge strength minus that of the surroundings (8 and 80 screen pixels), for each viewer."""
    image = load_image(gaze.root, name)
    edges = edge_strength(image.resize(gaze.grid(name)[::-1], Image.Resampling.BILINEAR))
    contrast = gaussian_filter(edges, 2) - gaussian_filter(edges, 20)
    return dict.fromkeys(gaze.viewers(name), contrast)


def other_viewers(gaze: Gaze, name: str) -> dict[str, np.ndarray]:
    """For each viewer, the map of all other viewers. It uses no image content."""
    maps, (height, width) = viewer_maps(gaze, name, max(DURATIONS)), gaze.grid(name)
    others = (maps.sum(axis=0) - maps).reshape(-1, max(1, height // 2), max(1, width // 2))
    return dict(zip(gaze.viewers(name), others, strict=True))


def shifted_values(
    field: np.ndarray, points: pd.DataFrame, shown: tuple[float, float]
) -> np.ndarray:
    """Standardized `field` at each point after each shift, as a `(points, shifts)` array."""
    # Outside of the screenshot, the field has its mean, which is 0.
    padded = np.pad((field - field.mean()) / max(field.std(), 1e-9), 1)
    rows, cols = (
        np.floor((points[key].to_numpy()[:, None] + SHIFTS / length) * size).clip(-1, size) + 1
        for key, length, size in zip("yx", shown, field.shape, strict=True)
    )
    values = padded[rows.astype(int)[:, :, None], cols.astype(int)[:, None, :]]
    return values.reshape(len(points), -1)


def shift_scores(
    gaze: Gaze,
    names: list[str],
    fields: Callable[[Gaze, str], dict[str, np.ndarray]] = edge_contrast,
) -> pd.DataFrame:
    """
    Sum of the field at the fixations on the screenshots `names` after each shift.

    Rows are a `viewer`, a `band` of the vertical position, and a `window` of the start time.
    `DURATIONS` limits the windows. Columns are the shifts `dy, dx`.
    """

    def score(name: str) -> dict[tuple[str, int, int], np.ndarray]:
        points, shown, result = gaze.points(name, max(DURATIONS)), shown_size(gaze.root, name), {}
        for viewer, field in fields(gaze, name).items():
            own = points[points["viewer"] == viewer]
            values, bands = shifted_values(field, own, shown), np.digitize(own["y"], BANDS)
            windows = np.digitize(own["onset"], DURATIONS)
            for band, window in set(zip(bands.tolist(), windows.tolist(), strict=True)):
                chosen = (bands == band) & (windows == window)
                result[viewer, band, window] = values[chosen].sum(axis=0)
        return result

    total: dict[tuple[str, int, int], np.ndarray] = {}
    with ThreadPoolExecutor(8) as pool:
        for part in pool.map(score, names):
            for key, values in part.items():
                total[key] = total.get(key, 0) + values
    return pd.DataFrame(
        np.stack(list(total.values())),
        pd.MultiIndex.from_tuples(list(total), names=["viewer", "band", "window"]),
        pd.MultiIndex.from_product([SHIFTS, SHIFTS], names=["dy", "dx"]),
    )


def best_shift(scores: pd.DataFrame, level: str = "viewer") -> pd.DataFrame:
    """Shift `dx, dy` in screen pixels with the highest score of each viewer, band, or window."""
    best = scores.groupby(level=level).sum().idxmax(axis=1)
    return pd.DataFrame(best.to_list(), best.index, columns=["dy", "dx"])[["dx", "dy"]]
