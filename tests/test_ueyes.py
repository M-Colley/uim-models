import numpy as np
import pytest
import torch
from PIL import Image

from uim_models.ueyes import UEyes, letterbox, load_fixations, make_split, map_path


def test_letterbox():
    assert letterbox(40, 80, 56) == (14, 0, 28, 56)
    assert letterbox(80, 40, 56) == (0, 14, 56, 28)


def test_split_has_no_leakage(ueyes_root, tmp_path):
    table = make_split(ueyes_root, tmp_path / "split.csv").set_index("id")
    assert table.at["t0", "split"] == "dropped"  # duplicate of a test image
    assert table.at["t1", "group"] == table.at["t2", "group"]
    assert table.at["t1", "split"] == table.at["t2", "split"]
    assert (table.loc[[f"s{i}" for i in range(8)], "split"] == "test").all()
    groups = {name: set(part["group"]) for name, part in table.groupby("split")}
    assert not groups["train"] & groups["val"]
    assert not (groups["train"] | groups["val"]) & groups["test"]
    assert 2 <= (table["split"] == "val").sum() <= 7


def test_item(ueyes_root, tmp_path):
    make_split(ueyes_root, tmp_path / "split.csv")
    data = UEyes(ueyes_root, tmp_path / "split.csv", "test", size=56)
    for item in (data[0], data[1]):  # landscape and portrait
        mask = item["mask"][0]
        assert item["image"].shape == (3, 56, 56)
        assert mask.sum() == 28 * 56
        assert item["heatmaps"].sum((1, 2)).tolist() == pytest.approx([1, 1, 1])
        assert not item["heatmaps"][:, ~mask].any()
        assert not item["fixations"][:, ~mask].any()
        assert set(torch.unique(item["fixations"]).tolist()) == {0.0, 1.0}


def test_fixations_in_jpeg_maps(ueyes_root):
    path = map_path(ueyes_root, "fixmaps", 3, "s7")
    assert path.suffix == ".jpg"
    points = np.zeros((40, 80), dtype=np.uint8)
    points[[3, 20, 21, 37], [5, 60, 61, 9]] = 255
    Image.fromarray(points).save(path)
    assert np.count_nonzero(np.asarray(Image.open(path))) > 4  # compression adds faint pixels
    assert np.array_equal(load_fixations(ueyes_root, "s7", 3), points > 0)
    Image.fromarray(points // 3).save(path)
    with pytest.raises(ValueError, match="no fixation"):
        load_fixations(ueyes_root, "s7", 3)
