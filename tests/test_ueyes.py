from itertools import combinations

import numpy as np
import pytest
from conftest import write_log
from PIL import Image

from uim_models.ueyes import (
    BLUR,
    Gaze,
    UEyes,
    agreement,
    letterbox,
    load_image,
    make_split,
    viewer_maps,
)


def test_letterbox():
    assert letterbox(40, 80, 56) == (14, 0, 28, 56)
    assert letterbox(80, 40, 56) == (0, 14, 56, 28)


def test_split_has_no_leakage(ueyes_root, tmp_path):
    table = make_split(ueyes_root, tmp_path / "split.csv").set_index("id")
    assert table.at["t0", "split"] == "dropped"  # a test image in other colors
    assert table.at["t1", "group"] == table.at["t2", "group"]
    assert table.at["t1", "split"] == table.at["t2", "split"]
    assert (table.loc[[f"s{i}" for i in range(8)], "split"] == "test").all()
    assert (table["block"] == 1).all()
    groups = {name: set(part["group"]) for name, part in table.groupby("split")}
    assert not groups["train"] & groups["val"]
    assert not (groups["train"] | groups["val"]) & groups["test"]
    assert 2 <= (table["split"] == "val").sum() <= 7


def test_item(ueyes_root, tmp_path):
    make_split(ueyes_root, tmp_path / "split.csv")
    data = UEyes(Gaze(ueyes_root), tmp_path / "split.csv", "test", size=56)
    for item in (data[0], data[1]):  # landscape and portrait
        mask = item["mask"][0]
        assert item["image"].shape == (3, 56, 56)
        assert str(item["image"].dtype) == "torch.uint8"
        assert mask.shape == (28, 28)
        assert mask.sum() == 14 * 28
        assert item["heatmaps"].sum((1, 2)).tolist() == pytest.approx([1, 1, 1])
        assert not item["heatmaps"][:, ~mask].any()
        assert not item["fixations"][:, ~mask].any()
        assert item["fixations"].any()


def one_viewer(root, *rows):
    """Gaze data of `s0` (landscape) from one viewer."""
    for path in (root / "eyetracker_logs").iterdir():
        path.unlink()
    write_log(root, "KH001", [("s0.png", *row) for row in rows])


def test_points(ueyes_root):
    one_viewer(
        ueyes_root,
        (0.0, 0.3, 0.1, 0.1, 0.9, 0.8, 1),  # started on the previous screenshot
        (0.4, 0.4, 0.5, 0.5, 0.25, 0.5, 1),
        (0.9, 0.5, 0.75, 0.7, 0.5, 0.5, 0),  # ends after 1 s, invalid sample
        (2.0, 0.5, 0.5, 0.05, 0.5, 0.5, 1),  # above the screenshot
        (2.6, 0.2, 0.25, 0.3, 0.5, 0.05, 1),
    )
    # The screenshot of 80 x 40 pixels covers 1920 x 960 of the 1920 x 1200 screen pixels.
    gaze = Gaze(ueyes_root)
    first = gaze.points("s0", 1)
    assert first["x"].tolist() == pytest.approx([0.5, 0.75])
    assert first["y"].tolist() == pytest.approx([0.5, 0.75])
    assert first["weight"].tolist() == pytest.approx([0.4, 0.1])
    assert gaze.points("s0", 3)["y"].tolist() == pytest.approx([0.5, 0.75, 0.25])
    published = Gaze(ueyes_root, published=True)
    assert published.points("s0", 1)["x"].tolist() == pytest.approx([0.9, 0.25])
    assert published.points("s0", 7)["x"].tolist() == pytest.approx([0.9, 0.25, 0.5])
    assert published.points("s0", 7)["weight"].tolist() == pytest.approx([0.3, 0.4, 0.5])


def test_offsets_move_the_fixations_of_each_viewer(ueyes_root, tmp_path):
    one_viewer(ueyes_root, (0.5, 0.4, 0.5, 0.5, 0.1, 0.1, 1), (1.5, 0.4, 0.5, 0.05, 0.1, 0.1, 1))
    write_log(ueyes_root, "KH002", [("s0.png", 0.5, 0.4, 0.5, 0.5, 0.1, 0.1, 1)])
    offsets = tmp_path / "offsets.csv"
    offsets.write_text("viewer,dx,dy\nKH001,192,96\nKH002,0,-96\n", encoding="utf-8")
    # The screenshot of 80 x 40 pixels covers 1920 x 960 screen pixels.
    points = Gaze(ueyes_root, offsets).points("s0", 7)
    assert points["x"].tolist() == pytest.approx([0.6, 0.6, 0.5])
    assert points["y"].tolist() == pytest.approx([0.6, 0.0375, 0.4])
    offsets.write_text("viewer,dx,dy\nKH001,192,96\n", encoding="utf-8")
    with pytest.raises(KeyError, match="KH002"):
        Gaze(ueyes_root, offsets)
    with pytest.raises(ValueError, match="published"):
        Gaze(ueyes_root, offsets, published=True)


def test_no_fixation(ueyes_root):
    one_viewer(ueyes_root, (0.0, 7.0, 0.5, 0.5, 0.5, 0.5, 1), (2.0, 1.0, 0.5, 0.5, 0.5, 0.5, 1))
    with pytest.raises(ValueError, match="no fixation"):
        Gaze(ueyes_root).points("s0", 1)


@pytest.mark.parametrize("shape", [(240, 480), (300, 300)])
def test_blur_is_round_on_the_screen(ueyes_root, shape):
    one_viewer(ueyes_root, (0.5, 0.4, 0.5, 0.5, 0.5, 0.5, 1))
    gaze = Gaze(ueyes_root)
    density = gaze.density("s0", gaze.points("s0", 1), shape).astype(float)
    assert density.sum() == pytest.approx(1)
    for axis, length in enumerate((960, 1920)):
        position = (np.arange(shape[axis]) + 0.5) * length / shape[axis]
        marginal = density.sum(1 - axis)
        variance = marginal @ position**2 - (marginal @ position) ** 2
        assert np.sqrt(variance) == pytest.approx(BLUR, rel=0.02)


def test_transparent_pixels_become_white(ueyes_root):
    pixels = np.zeros((40, 80, 4), dtype=np.uint8)
    pixels[:, 40:, 3] = 255
    Image.fromarray(pixels).save(ueyes_root / "images" / "s0.png")
    rgb = np.asarray(load_image(ueyes_root, "s0"))
    assert (rgb[:, :40] == 255).all() and (rgb[:, 40:] == 0).all()


def test_agreement_between_viewers(ueyes_root):
    one_viewer(ueyes_root, (0.5, 1.0, 0.5, 0.5, 0, 0, 1))
    write_log(ueyes_root, "KH002", [("s0.png", 0.5, 1.0, 0.5, 0.5, 0, 0, 1)])
    write_log(ueyes_root, "KH003", [("s0.png", 0.5, 0.0, 0.2, 0.2, 0, 0, 1)])  # no viewing time
    gaze = Gaze(ueyes_root)
    maps = viewer_maps(gaze, "s0", 7)
    assert maps.sum(axis=1).tolist() == pytest.approx([1, 1, 0])
    assert agreement(maps[:2]) == pytest.approx(1)
    assert np.isfinite(agreement(maps))
    assert np.isnan(agreement(maps[:1]))
    together = gaze.points("s0", 7)
    height, width = gaze.grid("s0")
    density = gaze.density("s0", together, (height // 2, width // 2)).ravel()
    assert maps.sum(axis=0) / maps.sum() == pytest.approx(density, abs=1e-7)


@pytest.mark.parametrize("viewers", [4, 5, 8, 13])
def test_agreement_covers_all_halves(viewers):
    rng = np.random.default_rng(0)
    maps = rng.random((viewers, 40)) + rng.random(40)
    maps[0] = 0  # a viewer without a fixation
    values = [
        np.corrcoef(maps[list(half)].sum(axis=0), np.delete(maps, half, axis=0).sum(axis=0))[0, 1]
        for half in combinations(range(viewers), viewers // 2)
    ]
    # 13 viewers have 1,716 halves, so `agreement` draws a random sample of them.
    tolerance = 1e-9 if viewers < 13 else 0.01
    assert agreement(maps) == pytest.approx(np.mean(values), abs=tolerance)


def test_agreement_skips_empty_halves():
    maps = np.zeros((4, 10))
    maps[0, :5], maps[1, 3:8] = 1, 1
    assert agreement(maps) == pytest.approx(np.corrcoef(maps[0], maps[1])[0, 1])
