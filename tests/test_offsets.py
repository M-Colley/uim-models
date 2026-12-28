import numpy as np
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


def test_offsets_to_the_other_viewers(shifted_gaze):
    offsets = best_shift(shift_scores(shifted_gaze, shifted_gaze.names, other_viewers))
    differences = offsets.loc["KH002"] - offsets.loc["KH003"]
    assert differences["dy"] > 80
    assert differences["dx"] < -40
    assert offsets.abs().max().max() < SHIFTS[-1]
