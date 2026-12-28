"""
Print means, 95 % intervals, and paired differences from the output of `evaluate.py`.

The scores of an image are averaged over the seeds of a model. The intervals are BCa
bootstrap intervals over images. `noise_ceiling` is the expected CC of a perfect model,
which the disagreement between viewers limits.
"""

import argparse
from pathlib import Path

import pandas as pd

from uim_models.summary import markdown, summarize


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path, help="CSV file of `evaluate.py`")
    parser.add_argument("--reference", nargs="*", default=["category_mean"], metavar="MODEL")
    parser.add_argument("--resamples", type=int, default=10_000)
    args = parser.parse_args(argv)
    print(markdown(summarize(pd.read_csv(args.scores), args.reference, args.resamples)))


if __name__ == "__main__":
    main()
