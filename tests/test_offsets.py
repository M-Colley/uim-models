import runpy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import write_log
from PIL import Image

from uim_models.offsets import SHIFTS, best_shift, other_viewers, shift_scores
from uim_models.ueyes import SCREEN, Gaze

TRUE = {"KH001": (0, 48), "KH002": (-24, 96), "KH003": (32, -16)}


@pytest.fixture
def shifted_gaze(ueyes_root):
    """Three viewers who look at small squares, with a different error of the eye tracker each."""
    rng = np.random.default_rng(0)
    for path in (ueyes_root / "eyetracker_logs").iterdir():
        path.unlink()
    rows = {viewer: [] for viewer in TRUE}
    for i in range(20):
        pixels = np.full((*SCREEN[::-1], 3), 255, dtype=np.uint8)
        centers = rng.integers((300, 250), (1600, 950), (6, 2))
        for x, y in centers:
            pixels[y - 12 : y + 12, x - 12 : x + 12] = 0
        Image.fromarray(pixels).save(ueyes_root / "images" / f"new{i}.png")
        for viewer, (dx, dy) in TRUE.items():
            for onset, center in enumerate(rng.permutation(centers)):
                x, y = (center - (dx, dy) + rng.normal(0, 8, 2)) / SCREEN
                rows[viewer].append((f"new{i}.png", onset + 0.5, 0.4, x, y, x, y, 1))
    for viewer, own in rows.items():
        write_log(ueyes_root, viewer, own)
    return Gaze(ueyes_root)


def test_offsets_from_the_content(shifted_gaze):
    offsets = best_shift(shift_scores(shifted_gaze, shifted_gaze.names))
    assert list(offsets.index) == list(TRUE)
    assert offsets.to_numpy() == pytest.approx(np.array(list(TRUE.values())), abs=8)


def test_offsets_by_the_start_of_the_fixation(shifted_gaze):
    scores = shift_scores(shifted_gaze, shifted_gaze.names).loc[["KH002"]]
    windows = best_shift(scores, "window")
    assert list(windows.index) == [0, 1, 2]
    assert windows.to_numpy() == pytest.approx(np.array([TRUE["KH002"]] * 3), abs=16)


def test_offsets_to_the_other_viewers(shifted_gaze):
    offsets = best_shift(shift_scores(shifted_gaze, shifted_gaze.names, other_viewers))
    differences = offsets.loc["KH002"] - offsets.loc["KH003"]
    assert differences["dy"] > 80
    assert differences["dx"] < -40
    assert offsets.abs().max().max() < SHIFTS[-1]


def test_shift_of_the_maps_of_a_model(shifted_gaze, tmp_path, capsys):
    names, folder = shifted_gaze.names, tmp_path / "maps" / "7s"
    folder.mkdir(parents=True)
    for name in names:
        density = shifted_gaze.density(name, shifted_gaze.points(name, 7), shifted_gaze.grid(name))
        np.save(folder / f"{name}.npy", density)
    pd.DataFrame({"id": names, "split": "val"}).to_csv(tmp_path / "split.csv", index=False)
    offsets = pd.DataFrame({"dx": 0, "dy": 48}, pd.Index(TRUE, name="viewer"))
    offsets.to_csv(tmp_path / "offsets.csv")
    script = Path(__file__).parents[1] / "scripts" / "check_offsets.py"
    runpy.run_path(str(script))["main"](
        [
            f"model={folder.parent}",
            f"--data={shifted_gaze.root}",
            f"--split={tmp_path / 'split.csv'}",
            f"--offsets={tmp_path / 'offsets.csv'}",
        ]
    )
    rows = [line.split(" | ") for line in capsys.readouterr().out.splitlines()[2:]]
    assert [(row[1], row[2].split()[0]) for row in rows] == [("recorded", "0"), ("corrected", "48")]
