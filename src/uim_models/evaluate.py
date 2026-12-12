"""
Saliency evaluation with pysaliency and bootstrap intervals over images.

Measures follow the MIT/Tuebingen saliency benchmark as implemented in
pysaliency: CC, KLD, NSS, SIM, AUC-Judd, and shuffled AUC.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pysaliency
from pysaliency import metrics
from pysaliency.saliency_map_models import RandomNoiseSaliencyMapModel
from scipy import stats

MEASURES = ("CC", "KLD", "NSS", "SIM", "AUC_Judd", "sAUC")


class _IdentityModel(pysaliency.SaliencyMapModel):
    """Treats each stimulus as its own saliency map, so pysaliency scores precomputed maps."""

    def __init__(self) -> None:
        super().__init__(caching=False)

    def _saliency_map(self, stimulus: np.ndarray) -> np.ndarray:
        return np.asarray(stimulus, dtype=float)


@dataclass(frozen=True)
class Interval:
    mean: float
    low: float
    high: float


def per_image_scores(
    predictions: Sequence[np.ndarray],
    densities: Sequence[np.ndarray],
    fixation_maps: Sequence[np.ndarray],
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """
    Score each image.

    `densities` are the empirical saliency maps (blurred fixations or
    importance maps). `fixation_maps` are binary maps of fixated pixels.
    All three sequences have one 2D array per image with equal shapes.
    """
    if not len(predictions) == len(densities) == len(fixation_maps):
        raise ValueError("predictions, densities, and fixation_maps differ in length")
    xs, ys, ns = [], [], []
    scores: dict[str, list[float]] = {"CC": [], "KLD": [], "NSS": [], "SIM": []}
    for n, (pred, dens, fix) in enumerate(zip(predictions, densities, fixation_maps, strict=True)):
        if not pred.shape == dens.shape == fix.shape:
            raise ValueError(f"image {n}: shapes differ")
        y, x = np.nonzero(fix)
        xs.append(x)
        ys.append(y)
        ns.append(np.full(len(x), n))
        scores["CC"].append(metrics.CC(pred, dens))
        scores["KLD"].append(metrics.MIT_KLDiv(pred, dens))
        scores["NSS"].append(float(np.mean(metrics.NSS(pred, x, y))))
        scores["SIM"].append(metrics.SIM(pred, dens))
    stimuli = pysaliency.Stimuli([np.asarray(p, dtype=float) for p in predictions])
    fixations = pysaliency.Fixations.create_without_history(
        np.concatenate(xs).astype(float), np.concatenate(ys).astype(float), np.concatenate(ns)
    )
    model = _IdentityModel()
    judd = RandomNoiseSaliencyMapModel(model, noise_size=1e-7, random_seed=seed)
    out = {k: np.asarray(v, dtype=float) for k, v in scores.items()}
    out["AUC_Judd"] = np.asarray(
        judd.AUC_per_image(stimuli, fixations, nonfixations="unfixated", thresholds="fixations")
    )
    out["sAUC"] = np.asarray(model.AUC_per_image(stimuli, fixations, nonfixations="shuffled"))
    return out


def center_bias(shape: tuple[int, int], width: float = 0.5) -> np.ndarray:
    """Gaussian center-bias baseline of pysaliency."""
    model = pysaliency.GaussianSaliencyMapModel(width=width)
    return np.asarray(model.saliency_map(np.zeros((*shape, 3), dtype=np.uint8)), dtype=float)


def bootstrap(scores: np.ndarray, seed: int = 0, n_resamples: int = 10_000) -> Interval:
    """Mean and 95 % BCa bootstrap interval over images."""
    values = np.asarray(scores, dtype=float)
    values = values[np.isfinite(values)]
    result = stats.bootstrap(
        (values,),
        np.mean,
        confidence_level=0.95,
        n_resamples=n_resamples,
        method="BCa",
        rng=np.random.default_rng(seed),
    )
    ci = result.confidence_interval
    return Interval(float(values.mean()), float(ci.low), float(ci.high))
