"""
Train each seed of a configuration into `runs/<name>-seed<n>`. Rerun to resume.

With `--search`, train every combination of the values in the `[search]` table. Run names
contain these settings, so a run of the chosen combination is never trained twice.
"""

import argparse
from itertools import product
from pathlib import Path
from statistics import mean

from uim_models.training import fit, load_config


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--search", action="store_true", help="train all combinations")
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    args = parser.parse_args(argv)
    config = load_config(args.config)
    grid = config["search"] if args.search else {key: [config[key]] for key in config["search"]}
    runs = {}
    for values in product(*grid.values()):
        settings = dict(zip(grid, values, strict=True))
        runs["-".join([args.config.stem, *(f"{k}{v:g}" for k, v in settings.items())])] = settings
    scores = {name: [] for name in runs}
    for seed in config["seeds"]:
        for name, settings in runs.items():
            scores[name].append(fit(config | settings, args.runs / f"{name}-seed{seed}", seed))
    for name, values in scores.items():
        seeds = ", ".join(f"{value:.4f}" for value in values)
        print(f"{name}: validation CC {mean(values):.4f} (seeds: {seeds})")


if __name__ == "__main__":
    main()
