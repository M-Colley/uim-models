"""
Means, bootstrap intervals, and paired differences of the scores per image.

This module needs only NumPy, pandas, and SciPy.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

MEASURES = ("CC", "KLD", "NSS", "SIM", "AUC_Judd", "sAUC")
VIEWERS = "viewer_halves"  # marks rows with the agreement between two halves of the viewers


@dataclass(frozen=True)
class Interval:
    mean: float
    low: float
    high: float


def bootstrap(scores: np.ndarray, seed: int = 0, n_resamples: int = 10_000) -> Interval:
    """Mean and 95 % BCa bootstrap interval over images, NaN without variation."""
    values = np.asarray(scores, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 2 or np.ptp(values) == 0:
        return Interval(float(values.mean()) if len(values) else np.nan, np.nan, np.nan)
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


def summarize(
    scores: pd.DataFrame, references: Sequence[str] = (), n_resamples: int = 10_000
) -> pd.DataFrame:
    """
    Means over images with 95 % intervals: all measures, and the CC of each category.

    `scores` has one row per model, seed, duration, and image, as `scripts/evaluate.py`
    writes it. The scores of an image are averaged over the seeds, and `seed_sd` is the
    standard deviation of the mean score over the seeds. Rows with a `reference` hold paired
    differences: model minus reference on the same image. The model `noise_ceiling` is
    computed from the rows of `VIEWERS`.
    """
    unknown = set(references) - set(scores["model"])
    if unknown:
        raise ValueError(f"no scores of {sorted(unknown)}")
    rows = []
    subsets = [("all", scores), *scores.groupby("category")]
    for category, subset in subsets:
        for (duration, measure), images in (
            ((duration, measure), group.pivot_table(measure, "id", ["model", "seed"], sort=False))
            for duration, group in subset.groupby("duration")
            for measure in (MEASURES if category == "all" else MEASURES[:1])
        ):
            means = images.T.groupby(level="model", sort=False).mean().T
            spread = images.mean().groupby(level="model").std()
            keys = {"duration": duration, "category": category, "measure": measure}
            for reference in ("", *references):
                values = means
                if reference:
                    if reference not in means:
                        continue
                    values = means.drop(columns=VIEWERS, errors="ignore")
                    values = values.sub(means[reference], axis=0).drop(columns=reference)
                for model, column in values.items():
                    interval = bootstrap(column.to_numpy(), n_resamples=n_resamples)
                    row = {"model": model, "reference": reference, **keys}
                    row |= {"n": column.count(), "seed_sd": np.nan if reference else spread[model]}
                    if model == VIEWERS:
                        row["model"], interval = "noise_ceiling", noise_ceiling(interval)
                    rows.append(row | vars(interval))
    return pd.DataFrame(rows)


def cells(table: pd.DataFrame) -> list[str]:
    """`mean [low, high]` of each row of `summarize`."""
    intervals = table[["mean", "low", "high"]].itertuples(index=False)
    return ["{:.3f} [{:.3f}, {:.3f}]".format(*interval) for interval in intervals]


def markdown_table(header: Sequence[str], rows: Iterable[Sequence[str]]) -> str:
    lines = (header, ["---"] * len(header), *rows)
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def markdown(table: pd.DataFrame) -> str:
    """The output of `summarize` as Markdown tables."""
    table = table.assign(cell=cells(table))
    lines = []
    for reference, group in table.groupby("reference", sort=False):
        kind = f"Differences to {reference}" if reference else "Scores"
        overall = group["category"] == "all"
        for title, rows, column in (
            (kind, group[overall], "measure"),
            (f"{kind}, CC by category", group[~overall], "category"),
        ):
            wide = rows.pivot_table("cell", ["duration", "model"], column, "first", "", sort=False)
            sizes = sorted({rows["n"].min(), rows["n"].max()})
            lines += [f"## {title}", ""]
            lines += [f"Means over {' to '.join(map(str, sizes))} images with 95 % intervals.", ""]
            body = [[f"{duration} s", model, *row] for (duration, model), *row in wide.itertuples()]
            lines += [markdown_table(["Duration", "Model", *wide.columns], body), ""]
    return "\n".join(lines)
