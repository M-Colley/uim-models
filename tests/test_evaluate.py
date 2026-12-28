import numpy as np
import pandas as pd
import pytest

from uim_models.evaluate import center_bias, per_image_scores
from uim_models.summary import (
    MEASURES,
    VIEWERS,
    Interval,
    bootstrap,
    markdown,
    noise_ceiling,
    summarize,
)


def sample(rng, n=6, shape=(24, 32)):
    densities, fixations = [], []
    for _ in range(n):
        fix = np.zeros(shape)
        fix[rng.integers(0, shape[0], 8), rng.integers(0, shape[1], 8)] = 1
        dens = fix + 1e-3
        densities.append(dens / dens.sum())
        fixations.append(fix)
    return densities, fixations


def test_perfect_prediction_beats_center_bias():
    rng = np.random.default_rng(0)
    densities, fixations = sample(rng)
    perfect = per_image_scores(densities, densities, fixations)
    cb = center_bias(densities[0].shape)
    baseline = per_image_scores([cb] * len(densities), densities, fixations)
    assert set(perfect) == set(MEASURES)
    assert perfect["CC"] == pytest.approx(1.0)
    assert perfect["KLD"] == pytest.approx(0.0, abs=1e-6)
    assert perfect["SIM"] == pytest.approx(1.0)
    for name in ("CC", "NSS", "SIM", "AUC_Judd"):
        assert perfect[name].mean() > baseline[name].mean()
    assert perfect["KLD"].mean() < baseline["KLD"].mean()


def test_bootstrap_interval_contains_mean():
    scores = np.random.default_rng(1).normal(0.5, 0.1, 50)
    interval = bootstrap(scores, n_resamples=2000)
    assert interval.low < interval.mean < interval.high


def test_noise_ceiling_matches_simulated_viewers():
    rng = np.random.default_rng(0)
    truth = rng.normal(size=50_000)
    viewers = truth + rng.normal(scale=3, size=(8, 50_000))
    halves = np.corrcoef(viewers[:4].mean(axis=0), viewers[4:].mean(axis=0))[0, 1]
    measured = np.corrcoef(viewers.mean(axis=0), truth)[0, 1]
    assert noise_ceiling(Interval(halves, -0.1, 1)).mean == pytest.approx(measured, abs=0.02)
    assert noise_ceiling(Interval(halves, -0.1, 1)).low == 0
    assert noise_ceiling(Interval(halves, -0.1, 1)).high == 1


def test_summary_pairs_images_and_averages_seeds():
    rng = np.random.default_rng(0)
    ids, base = [f"s{i}" for i in range(40)], rng.normal(0.5, 0.2, 40)
    runs = {
        ("ours", 1): base + 0.1,
        ("ours", 2): base + 0.3 + rng.normal(0, 0.01, 40),
        ("rival", 1): base,
        (VIEWERS, 1): np.where(np.arange(40) < 20, 0.6, 0.8),
    }
    scores = pd.concat(
        pd.DataFrame({"id": ids, "category": ["web", "poster"] * 20, "CC": values}).assign(
            model=model, seed=seed, duration=7, **dict.fromkeys(MEASURES[1:], np.nan)
        )
        for (model, seed), values in runs.items()
    )
    scores = scores.sample(frac=1, random_state=0)  # The order of the rows does not matter.
    table = summarize(scores, ["rival"], 500).set_index(["model", "reference", "category"])
    ours, difference = table.loc[("ours", "", "all")], table.loc[("ours", "rival", "all")]
    assert ours["n"] == 40
    assert ours["mean"] == pytest.approx(base.mean() + 0.2, abs=0.01)
    assert ours["seed_sd"] == pytest.approx(0.2 / 2**0.5, abs=0.01)
    assert difference["mean"] == pytest.approx(0.2, abs=0.01)
    assert 0 < difference["high"] - difference["low"] < 0.01 < ours["high"] - ours["low"]
    assert table.loc[("ours", "rival", "web")]["n"] == 20
    ceiling = noise_ceiling(Interval(0.7, 0, 1)).mean
    assert table.loc[("noise_ceiling", "", "all")]["mean"] == pytest.approx(ceiling)
    assert ("noise_ceiling", "rival", "all") not in table.index
    text = markdown(table.reset_index())
    assert "## Differences to rival, CC by category" in text
    assert f"| 7 s | rival | {base.mean():.3f} [" in text
    with pytest.raises(ValueError, match="unknown"):
        summarize(scores, ["unknown"])
