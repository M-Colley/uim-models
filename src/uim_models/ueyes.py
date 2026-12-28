"""
UEyes (Zenodo 10.5281/zenodo.8010312): gaze data, split, letterbox, and PyTorch dataset.

`root` is the extracted `UEyes_dataset` directory.
"""

import math
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import Dataset

# Columns of `image_types.csv`, which is separated by semicolons.
CSV_COLUMNS = {
    "name": "Image Name",
    "category": "Category",
    "block": "Block",
    "split": "Train/Test",
}
# Columns of the eye tracker logs. `FPOG` is the position of the fixation. `BPOG` is the
# gaze sample at the end of the fixation. Positions are fractions of the screen.
LOG_COLUMNS = {
    "MEDIA_NAME": "name",
    "FPOGS": "onset",
    "FPOGD": "duration",
    "FPOGX": "x",
    "FPOGY": "y",
    "BPOGX": "sample_x",
    "BPOGY": "sample_y",
    "BPOGV": "sample_valid",
}
CATEGORIES = ("web", "desktop", "mobile", "poster")
DURATIONS = (1, 3, 7)  # seconds
SCREEN = (1920, 1200)  # pixels; each screenshot was centered and scaled to fit
BLUR = 40  # screen pixels, about one degree of visual angle, as in the published heatmaps
ONSET = 0.02  # seconds; fixations with an earlier onset started on the previous screenshot
SIZE = 518
PAD_COLOR = (124, 116, 104)  # ImageNet mean, so padding is near zero after normalization
# Smallest correlation between the edge maps of near-duplicates.
SIMILARITY = 0.75


@cache
def _file_names(root: Path) -> dict[str, str]:
    """File names of the screenshots by stem. The extensions differ."""
    return {path.stem: path.name for path in (root / "images").iterdir()}


def image_path(root: Path, name: str) -> Path:
    return root / "images" / _file_names(root)[name]


def load_image(root: Path, name: str) -> Image.Image:
    """Screenshot in RGB. Transparent pixels become white."""
    with Image.open(image_path(root, name)) as image:
        if not image.has_transparency_data:
            return image.convert("RGB")
        rgba = image.convert("RGBA")
    return Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("RGB")


@cache
def shown_size(root: Path, name: str) -> tuple[float, float]:
    """Height and width of the screenshot on the screen of the study, in screen pixels."""
    with Image.open(image_path(root, name)) as image:
        width, height = image.size
    scale = min(SCREEN[0] / width, SCREEN[1] / height)
    return height * scale, width * scale


def read_logs(root: Path) -> pd.DataFrame:
    """One row per fixation, in temporal order within each `session` (one viewer and block)."""
    logs = []
    for path in sorted((root / "eyetracker_logs").glob("*_fixations.csv")):
        block, viewer = path.name.split("_")[:2]
        log = pd.read_csv(path, usecols=[*LOG_COLUMNS]).rename(columns=LOG_COLUMNS)
        logs.append(log.assign(viewer=viewer, session=f"{block}_{viewer}"))
    return pd.concat(logs, ignore_index=True)


class Gaze:
    """
    Fixations of each screenshot, and the maps computed from them.

    The published maps show one gaze sample from the end of each fixation. This class
    uses the position of the fixation. It drops fixations that started on the previous
    screenshot. The recorded positions lie above the content that the viewers looked at.
    `offsets` is a table with the shift `dx, dy` of each viewer in screen pixels, and
    without it, the positions stay as recorded. `docs/ueyes.md` gives the reasons.
    `published=True` reproduces the published maps.
    """

    def __init__(
        self,
        root: Path,
        offsets: Path | None = None,
        published: bool = False,
        logs: pd.DataFrame | None = None,
    ) -> None:
        if published and offsets is not None:
            raise ValueError("the published maps contain no correction of the offsets")
        self.root, self.published = Path(root), published
        logs = read_logs(self.root) if logs is None else logs
        if published:
            logs = logs[logs["sample_valid"] == 1].drop(columns=["x", "y"])
            logs = logs.rename(columns={"sample_x": "x", "sample_y": "y"})
        else:
            logs = logs[logs["onset"] >= ONSET]
        logs = logs[["name", "viewer", "x", "y", "onset", "duration"]]
        if offsets is not None:
            shifts = pd.read_csv(offsets, index_col="viewer").loc[logs["viewer"], ["dx", "dy"]]
            logs = logs.assign(**(logs[["x", "y"]] + shifts.to_numpy() / SCREEN))
        self._rows = {Path(name).stem: rows for name, rows in logs.groupby("name")}
        self.names = sorted(self._rows)

    def viewers(self, name: str) -> list[str]:
        """Viewers with a fixation on the screenshot."""
        return sorted(self.points(name, max(DURATIONS))["viewer"].unique())

    def points(self, name: str, duration: int) -> pd.DataFrame:
        """
        Fixations of the first `duration` seconds on the screenshot.

        `x` and `y` are fractions of its width and height, `onset` is the start in seconds,
        and `weight` is the viewing time.
        """
        rows, (height, width) = self._rows[name], shown_size(self.root, name)
        x = 0.5 + (rows["x"] - 0.5) * SCREEN[0] / width
        y = 0.5 + (rows["y"] - 0.5) * SCREEN[1] / height
        end = rows["onset"] + rows["duration"]
        if self.published:  # The published 7 s maps contain all fixations.
            time, weight = (end <= duration) | (duration == max(DURATIONS)), rows["duration"]
        else:
            time, weight = rows["onset"] < duration, end.clip(upper=duration) - rows["onset"]
        keep = time & x.between(0, 1, inclusive="left") & y.between(0, 1, inclusive="left")
        points = rows[["viewer", "onset"]].assign(x=x, y=y, weight=weight)[keep]
        if points.empty:
            raise ValueError(f"{name}: no fixation within {duration} s")
        return points

    def density(self, name: str, points: pd.DataFrame, shape: tuple[int, int]) -> np.ndarray:
        """Blurred viewing time on a grid of `shape`, with a sum of 1."""
        grid = np.zeros(shape)
        np.add.at(grid, cells(points, shape), points["weight"])
        blurred = gaussian_filter(grid, BLUR * np.divide(shape, shown_size(self.root, name)))
        return (blurred / blurred.sum()).astype(np.float32)

    def grid(self, name: str) -> tuple[int, int]:
        """Grid for the evaluation. One cell covers 4 x 4 screen pixels."""
        height, width = shown_size(self.root, name)
        return max(1, round(height / 4)), max(1, round(width / 4))


def cells(points: pd.DataFrame, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Row and column of each point on a grid of `shape`."""
    return (points["y"] * shape[0]).to_numpy(int), (points["x"] * shape[1]).to_numpy(int)


def fixation_map(points: pd.DataFrame, shape: tuple[int, int]) -> np.ndarray:
    """Binary map of the fixated cells."""
    fixated = np.zeros(shape, dtype=bool)
    fixated[cells(points, shape)] = True
    return fixated


def category_means(gaze: Gaze, table: pd.DataFrame, duration: int, size: int = 128) -> dict:
    """
    Mean density of the images in `table` per category, on a `size` x `size` grid.

    Resized to a screenshot, it predicts attention from the category alone. A
    model has to exceed this baseline to show that it uses the image content.
    """
    means = {}
    for category, names in table.groupby("category")["id"]:
        maps = [gaze.density(name, gaze.points(name, duration), (size, size)) for name in names]
        means[category] = np.mean(maps, axis=0)
    return means


def viewer_maps(gaze: Gaze, name: str, duration: int) -> np.ndarray:
    """Map of each viewer as a `(viewers, cells)` array. Their sum is the map of all viewers."""
    points, (height, width) = gaze.points(name, duration), gaze.grid(name)
    shape = max(1, height // 2), max(1, width // 2)
    viewers = gaze.viewers(name)
    maps = np.zeros((len(viewers), shape[0] * shape[1]))
    for row, viewer in zip(maps, viewers, strict=True):
        own = points[points["viewer"] == viewer]
        time = own["weight"].sum()
        if time > 0:  # some viewers have no fixation within 1 s
            row[:] = gaze.density(name, own, shape).ravel() * time
    return maps


def agreement(maps: np.ndarray, splits: int = 1000) -> float:
    """
    Mean CC between the maps of two halves of the viewers.

    It covers every way to halve them, or `splits` random ones if there are more.
    """
    viewers, half = len(maps), len(maps) // 2
    if math.comb(viewers, half) <= splits:
        halves = [np.isin(range(viewers), part) for part in combinations(range(viewers), half)]
    else:
        rng = np.random.default_rng(0)
        halves = [rng.permutation(viewers) < half for _ in range(splits)]
    first = np.array(halves, dtype=float)
    centered = maps - maps.mean(axis=1, keepdims=True)
    products = centered @ centered.T  # The CC between sums of maps follows from these.

    def product(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.einsum("si,ij,sj->s", a, products, b)

    scale = product(first, first) * product(1 - first, 1 - first)
    valid = scale > 0  # A half without fixations has no map.
    values = product(first, 1 - first)[valid] / np.sqrt(scale[valid])
    return float(values.mean()) if valid.any() else np.nan


def edge_strength(image: Image.Image) -> np.ndarray:
    """Root of the largest gradient over the color channels."""
    pixels = np.asarray(image, dtype=np.float32)
    return np.sqrt(np.hypot(*np.gradient(pixels, axis=(0, 1))).max(axis=2))


def letterbox(height: int, width: int, size: int = SIZE) -> tuple[int, int, int, int]:
    """Top, left, height, and width of the image inside a `size` x `size` square."""
    scale = size / max(height, width)
    h, w = max(1, round(height * scale)), max(1, round(width * scale))
    return (size - h) // 2, (size - w) // 2, h, w


def near_duplicate_groups(root: Path, names: list[str]) -> np.ndarray:
    """
    Group ids: connected components of screenshots with similar edges.

    UEyes contains posters in up to eight background colors. Edges ignore the color.
    A perceptual hash misses many of these copies.
    """

    def edges(name: str) -> np.ndarray:
        strength = edge_strength(load_image(root, name).resize((256, 256)))
        return strength.reshape(64, 4, 64, 4).mean(axis=(1, 3)).ravel()

    with ThreadPoolExecutor() as pool:
        similarity = np.corrcoef(list(pool.map(edges, names)))
    return connected_components(similarity >= SIMILARITY, directed=False)[1]


def make_split(root: Path, path: Path, seed: int = 0) -> pd.DataFrame:
    """
    Write `id, category, block, group, split` to `path`.

    The official test images stay `test`. Training images with a near-duplicate
    in the test set are `dropped`. About 10 % of the other training images are
    `val`, grouped by near-duplicates and stratified by category.
    """
    csv = pd.read_csv(root / "image_types.csv", sep=";", dtype=str)
    missing = set(CSV_COLUMNS.values()) - set(csv.columns)
    if missing:
        raise ValueError(f"image_types.csv misses {sorted(missing)}; it has {list(csv.columns)}")
    table = pd.DataFrame({key: csv[column].str.strip() for key, column in CSV_COLUMNS.items()})
    table["id"] = [Path(name).stem for name in table.pop("name")]
    if table["id"].duplicated().any():
        raise ValueError("image_types.csv lists an image twice")
    if set(table["category"]) != set(CATEGORIES):
        raise ValueError(f"unknown categories in {sorted(set(table['category']))}")
    # A spreadsheet changed some block numbers to the form "1,00E+00".
    table["block"] = table["block"].str.replace(",", ".").astype(float).astype(int)
    table["split"] = table["split"].str.lower()
    if set(table["split"]) != {"train", "test"}:
        raise ValueError(f"expected train and test, got {sorted(set(table['split']))}")
    table = table.sort_values("id", ignore_index=True)
    table["group"] = near_duplicate_groups(root, list(table["id"]))
    test_groups = set(table.loc[table["split"] == "test", "group"])
    table.loc[(table["split"] == "train") & table["group"].isin(test_groups), "split"] = "dropped"
    train = table.index[table["split"] == "train"]
    folds = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
    _, val = next(folds.split(train, table.loc[train, "category"], table.loc[train, "group"]))
    table.loc[train[val], "split"] = "val"
    table = table[["id", "category", "block", "group", "split"]]
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    return table


def read_split(path: Path, split: str) -> pd.DataFrame:
    table = pd.read_csv(path, dtype={"id": str})
    return table[table["split"] == split].reset_index(drop=True)


class UEyes(Dataset):
    """
    Letterboxed screenshots with maps for 1 s, 3 s, and 7 s.

    `image` holds bytes. The maps have half its resolution. At the default size, one cell
    covers 5 to 7 screen pixels, which is fine enough for a blur of 40 pixels. `heatmaps`
    sum to 1 over the valid cells of `mask`. `fixations` are binary.
    """

    def __init__(self, gaze: Gaze, split_csv: Path, split: str, size: int = SIZE) -> None:
        self.gaze, self.size = gaze, size
        self.table = read_split(split_csv, split)

    def __len__(self) -> int:
        return len(self.table)

    def __getitem__(self, index: int) -> dict:
        name, size = self.table.at[index, "id"], self.size // 2
        rgb = load_image(self.gaze.root, name)
        top, left, h, w = letterbox(rgb.height, rgb.width, size)
        square = Image.new("RGB", (2 * size, 2 * size), PAD_COLOR)
        square.paste(rgb.resize((2 * w, 2 * h), Image.Resampling.BILINEAR), (2 * left, 2 * top))
        area = (..., slice(top, top + h), slice(left, left + w))
        mask = torch.zeros(1, size, size, dtype=torch.bool)
        mask[area] = True
        heatmaps = torch.zeros(len(DURATIONS), size, size)
        fixations = torch.zeros(len(DURATIONS), size, size, dtype=torch.bool)
        points = [self.gaze.points(name, duration) for duration in DURATIONS]
        density = np.stack([self.gaze.density(name, p, (h, w)) for p in points])
        heatmaps[area] = torch.from_numpy(density)
        fixations[area] = torch.from_numpy(np.stack([fixation_map(p, (h, w)) for p in points]))
        return {
            "id": name,
            "image": torch.from_numpy(np.array(square)).permute(2, 0, 1),
            "mask": mask,
            "heatmaps": heatmaps,
            "fixations": fixations,
            "category": CATEGORIES.index(self.table.at[index, "category"]),
        }
