"""
Write the offset of each viewer to `offsets/ueyes.csv`, and print checks of the estimate.

The estimate uses the training images of the split. `docs/ueyes.md` describes the checks.
"""

import argparse
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd

from uim_models.data import data_dir
from uim_models.offsets import BANDS, best_shift, other_viewers, shift_scores
from uim_models.ueyes import DURATIONS, ONSET, SCREEN, Gaze, read_logs, read_split, shown_size


def outside(logs: pd.DataFrame, root: Path, offsets: pd.DataFrame) -> pd.DataFrame:
    """Share of fixations above and below the screen, for screenshots with its full height."""
    shown = {name: shown_size(root, Path(name).stem)[0] for name in logs["name"].unique()}
    logs = logs[(logs["onset"] >= ONSET) & (logs["name"].map(shown) > SCREEN[1] - 1)]
    shift = logs["viewer"].map(offsets["dy"]) / SCREEN[1]
    positions = {"recorded": logs["y"], "corrected": logs["y"] + shift}
    rows = {key: ((y < 0).mean(), (y >= 1).mean()) for key, y in positions.items()}
    return pd.DataFrame.from_dict(rows, orient="index", columns=["above", "below"])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=data_dir() / "ueyes/UEyes_dataset")
    parser.add_argument("--split", type=Path, default=Path("splits/ueyes.csv"))
    parser.add_argument("--out", type=Path, default=Path("offsets/ueyes.csv"))
    args = parser.parse_args(argv)
    logs = read_logs(args.data)
    names = list(np.random.default_rng(0).permutation(read_split(args.split, "train")["id"]))
    recorded = Gaze(args.data, logs=logs)
    halves = [shift_scores(recorded, names[start::2]) for start in (0, 1)]
    scores = halves[0].add(halves[1], fill_value=0)
    offsets = best_shift(scores)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    offsets.to_csv(args.out, lineterminator="\n")

    table = offsets.agg(["mean", "std", "min", "max"]).T
    table["r of two halves of the images"] = best_shift(halves[0]).corrwith(best_shift(halves[1]))
    relative = best_shift(shift_scores(recorded, names, other_viewers))
    table["r with the offset to the other viewers"] = offsets.corrwith(relative)
    print(f"{len(offsets)} viewers, {len(names)} images\n\n{table.round(2).to_string()}\n")
    print(outside(logs, args.data, offsets).to_string(float_format="{:.2%}".format), "\n")
    corrected = shift_scores(Gaze(args.data, args.out, logs=logs), names)
    rest = {"recorded": scores, "corrected": corrected}
    bands = [f"{low:.0%} to {high:.0%}" for low, high in pairwise((0, *BANDS, 1))]
    windows = [f"{low} to {high} s" for low, high in pairwise((0, *DURATIONS))]
    for level, title, limits in (
        ("band", "position on the screenshot", bands),
        ("window", "start of the fixation", windows),
    ):
        table = pd.DataFrame({key: best_shift(part, level)["dy"] for key, part in rest.items()})
        print(f"Vertical offset by {title}")
        print(table.rename(dict(enumerate(limits))).to_string(), "\n")


if __name__ == "__main__":
    main()
