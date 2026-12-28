"""
Saliency evaluation with pysaliency and bootstrap intervals over images.

Measures follow the MIT/Tuebingen saliency benchmark as implemented in
pysaliency: CC, KLD, NSS, SIM, AUC-Judd, and shuffled AUC.
"""

from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import pysaliency
from PIL import Image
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


def resize(array: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """The map on a grid of `shape`."""
    image = Image.fromarray(np.asarray(array, dtype=np.float32))
    return np.asarray(image.resize(shape[::-1], Image.Resampling.BILINEAR))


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
    stimuli = pysaliency.Stimuli([np.asarray(p) for p in predictions])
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


def noise_ceiling(agreement: Interval) -> Interval:
    """
    Expected CC of a model that predicts the map of infinitely many viewers.

    `agreement` is the mean CC between the maps of two halves of the viewers. The
    Spearman-Brown formula turns it into the reliability of the map of all viewers. The
    square root of the reliability is the expected CC. The formula needs the mean over
    images: averages of the results of single images are too low.
    """

    def expected(r: float) -> float:
        return float(np.sqrt(2 * max(r, 0) / (1 + max(r, 0))))

    return Interval(expected(agreement.mean), expected(agreement.low), expected(agreement.high))


def compare(
    scores: dict[tuple[str, int], dict[str, np.ndarray]],
    agreement: dict[int, np.ndarray],
    categories: np.ndarray,
    reference: str,
    n_resamples: int = 10_000,
) -> pd.DataFrame:
    """
    One row per model, duration, category, and measure.

    `scores` maps `(model, duration)` to the outputs of `per_image_scores`, stacked to
    `(seeds, images)`. The scores of an image are averaged over the seeds, and the
    intervals describe the variation over images. `seed_sd` is the standard deviation of
    the mean score over the seeds. The difference columns are paired: model minus
    `reference` on the same image. `agreement` holds the agreement between viewers per
    duration and image, for the rows of the noise ceiling.
    """

    def interval(values: np.ndarray) -> Interval:
        values = values[np.isfinite(values)]
        if len(values) < 2 or np.ptp(values) == 0:  # BCa is undefined
            mean = float(values.mean()) if len(values) else np.nan
            return Interval(mean, np.nan, np.nan)
        return bootstrap(values, n_resamples=n_resamples)

    rows = []
    for (model, duration), measures in scores.items():
        for category in ("all", *sorted(set(categories))):
            keep = slice(None) if category == "all" else categories == category
            for measure in MEASURES:
                seeds = measures[measure][:, keep]
                values = seeds.mean(axis=0)
                value = interval(values)
                row = {
                    "model": model,
                    "duration": duration,
                    "category": category,
                    "measure": measure,
                    "n": int(np.isfinite(values).sum()),
                    "seeds": len(seeds),
                    "seed_sd": np.nanmean(seeds, axis=1).std(ddof=1) if len(seeds) > 1 else np.nan,
                    "mean": value.mean,
                    "low": value.low,
                    "high": value.high,
                }
                if model != reference and (reference, duration) in scores:
                    baseline = scores[reference, duration][measure][:, keep].mean(axis=0)
                    diff = interval(values - baseline)
                    row |= {"diff": diff.mean, "diff_low": diff.low, "diff_high": diff.high}
                rows.append(row)
    for duration, halves in agreement.items():
        for category in ("all", *sorted(set(categories))):
            values = halves if category == "all" else halves[categories == category]
            ceiling = noise_ceiling(interval(values))
            row = {"model": "noise_ceiling", "duration": duration, "category": category}
            row |= {"measure": "CC", "n": int(np.isfinite(values).sum()), "seeds": 1}
            rows.append(row | asdict(ceiling))
    columns = ["model", "duration", "category", "measure", "n", "seeds", "mean", "low", "high"]
    return pd.DataFrame(rows, columns=[*columns, "seed_sd", "diff", "diff_low", "diff_high"])


def markdown(table: pd.DataFrame, reference: str) -> str:
    """Tables of means and of differences to the reference, with 95 % intervals."""
    lines = []
    for title, mean, low, high in (
        ("Scores", "mean", "low", "high"),
        (f"Differences to {reference}", "diff", "diff_low", "diff_high"),
    ):
        lines += [f"## {title}", "", "Means over images with 95 % bootstrap intervals.", ""]
        lines.append("| Duration | Category | Model | n | " + " | ".join(MEASURES) + " |")
        lines.append("| " + " | ".join(["---"] * (4 + len(MEASURES))) + " |")
        kept = table.dropna(subset=[mean])
        for _, group in kept.groupby(["duration", "category", "model"]):
            duration, category, model = group.iloc[0][["duration", "category", "model"]]
            cells = group.set_index("measure")
            values = [
                f"{cells.at[m, mean]:.3f} [{cells.at[m, low]:.3f}, {cells.at[m, high]:.3f}]"
                if m in cells.index
                else ""
                for m in MEASURES
            ]
            row = [f"{duration} s", category, model, str(cells["n"].max()), *values]
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")
    return "\n".join(lines)
