import numpy as np
import pytest

from uim_models.evaluate import MEASURES, bootstrap, center_bias, per_image_scores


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
