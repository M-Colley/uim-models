"""
UEyes (Zenodo 10.5281/zenodo.8010312): split, letterbox, and PyTorch dataset.

`root` is the extracted `UEyes_dataset` directory.
"""

from functools import lru_cache
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import Dataset

# Columns of `image_types.csv`. The names are assumed until the dataset is downloaded.
CSV_COLUMNS = {"name": "Image Name", "category": "Category", "block": "Block", "split": "Split"}
CATEGORIES = ("web", "desktop", "mobile", "poster")  # prefixes of the CSV values
DURATIONS = (1, 3, 7)  # seconds
SIZE = 518
PAD_COLOR = (124, 116, 104)  # ImageNet mean, so padding is near zero after normalization
# Maximum Hamming distance of two 64-bit perceptual hashes of near-duplicates.
HASH_DISTANCE = 4


@lru_cache
def _file_names(root: Path) -> dict[str, str]:
    """File names of the screenshots by stem. 1,283 are PNG and 697 are JPEG files."""
    return {path.stem: path.name for path in (root / "images").iterdir()}


def image_path(root: Path, name: str) -> Path:
    return root / "images" / _file_names(root)[name]


def map_path(root: Path, kind: str, duration: int, name: str) -> Path:
    """`kind` is `heatmaps` or `fixmaps`. A map has the file name of its screenshot."""
    return root / "saliency_maps" / f"{kind}_{duration}s" / _file_names(root)[name]


def _gray(path: Path) -> Image.Image:
    image = Image.open(path)
    if image.mode in ("RGB", "RGBA", "P"):
        rgb = np.asarray(image.convert("RGB"))
        if (rgb != rgb[..., :1]).any():
            raise ValueError(f"{path} is a color image, not a grayscale map")
    return image.convert("L")


def load_heatmap(root: Path, name: str, duration: int) -> np.ndarray:
    return np.asarray(_gray(map_path(root, "heatmaps", duration, name)), dtype=np.float32)


def load_fixations(root: Path, name: str, duration: int) -> np.ndarray:
    """
    Binary map of the fixated pixels.

    In a JPEG map, compression adds faint pixels around each fixation. A
    threshold in the middle of the range removes them and keeps the fixations.
    """
    fixations = np.asarray(_gray(map_path(root, "fixmaps", duration, name))) > 127
    if not fixations.any():
        raise ValueError(f"{name}: no fixation at {duration} s")
    return fixations


def category_means(root: Path, table: pd.DataFrame, duration: int, size: int = 128) -> dict:
    """
    Mean density of the images in `table` per category, on a `size` x `size` grid.

    Resized to a screenshot, it predicts attention from the category alone. A
    model has to exceed this baseline to show that it uses the image content.
    """
    means = {}
    for category, names in table.groupby("category")["id"]:
        total = np.zeros((size, size), dtype=np.float64)
        for name in names:
            heat = Image.fromarray(load_heatmap(root, name, duration))
            grid = np.asarray(heat.resize((size, size), Image.Resampling.BOX), dtype=np.float64)
            total += grid / grid.sum()
        means[category] = (total / len(names)).astype(np.float32)
    return means


def letterbox(height: int, width: int, size: int = SIZE) -> tuple[int, int, int, int]:
    """Top, left, height, and width of the image inside a `size` x `size` square."""
    scale = size / max(height, width)
    h, w = max(1, round(height * scale)), max(1, round(width * scale))
    return (size - h) // 2, (size - w) // 2, h, w


def near_duplicate_groups(root: Path, names: list[str]) -> np.ndarray:
    """Group ids: connected components of pairs with a small perceptual hash distance."""
    hashes = []
    for name in names:
        with Image.open(image_path(root, name)) as image:
            hashes.append(imagehash.phash(image.convert("RGB")).hash.ravel())
    bits = np.stack(hashes).astype(np.float32)
    distance = bits @ (1 - bits).T + (1 - bits) @ bits.T
    return connected_components(distance <= HASH_DISTANCE, directed=False)[1]


def make_split(root: Path, path: Path, seed: int = 0) -> pd.DataFrame:
    """
    Write `id, category, block, group, split` to `path`.

    The official test images stay `test`. Training images with a near-duplicate
    in the test set are `dropped`. About 10 % of the other training images are
    `val`, grouped by near-duplicates and stratified by category.
    """
    csv = pd.read_csv(root / "image_types.csv", dtype=str)
    missing = set(CSV_COLUMNS.values()) - set(csv.columns)
    if missing:
        raise ValueError(f"image_types.csv misses {sorted(missing)}; it has {list(csv.columns)}")
    table = pd.DataFrame({key: csv[column].str.strip() for key, column in CSV_COLUMNS.items()})
    table["id"] = [Path(name).stem for name in table.pop("name")]
    if table["id"].duplicated().any():
        raise ValueError("image_types.csv lists an image twice")

    def category(value: str) -> str:
        for prefix in CATEGORIES:
            if value.lower().startswith(prefix):
                return prefix
        raise ValueError(f"unknown category {value!r}")

    table["category"] = table["category"].map(category)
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

    `heatmaps` sum to 1 over the valid pixels of `mask`. `fixations` are binary.
    """

    def __init__(self, root: Path, split_csv: Path, split: str, size: int = SIZE) -> None:
        self.root, self.size = Path(root), size
        self.table = read_split(split_csv, split)

    def __len__(self) -> int:
        return len(self.table)

    def __getitem__(self, index: int) -> dict:
        name, size = self.table.at[index, "id"], self.size
        with Image.open(image_path(self.root, name)) as image:
            rgb = image.convert("RGB")
        top, left, h, w = letterbox(rgb.height, rgb.width, size)
        square = Image.new("RGB", (size, size), PAD_COLOR)
        square.paste(rgb.resize((w, h), Image.Resampling.BILINEAR), (left, top))
        mask = torch.zeros(1, size, size, dtype=torch.bool)
        mask[:, top : top + h, left : left + w] = True
        heatmaps = torch.zeros(len(DURATIONS), size, size)
        fixations = torch.zeros(len(DURATIONS), size, size)
        for i, duration in enumerate(DURATIONS):
            heat = Image.fromarray(load_heatmap(self.root, name, duration))
            heat = torch.from_numpy(np.array(heat.resize((w, h), Image.Resampling.BILINEAR)))
            if heat.sum() <= 0:
                raise ValueError(f"{name}: empty heatmap at {duration} s")
            heatmaps[i, top : top + h, left : left + w] = heat / heat.sum()
            # Move the fixated points instead of resizing, so none get lost.
            fix = load_fixations(self.root, name, duration)
            y, x = np.nonzero(fix)
            fixations[i, top + y * h // fix.shape[0], left + x * w // fix.shape[1]] = 1
        return {
            "id": name,
            "image": torch.from_numpy(np.array(square)).permute(2, 0, 1) / 255,
            "mask": mask,
            "heatmaps": heatmaps,
            "fixations": fixations,
            "category": CATEGORIES.index(self.table.at[index, "category"]),
        }
