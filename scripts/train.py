"""Train each seed of a configuration into `runs/<config>-seed<n>`. Rerun to resume."""

import argparse
from pathlib import Path

from uim_models.training import fit, load_config


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, help="default: all seeds of the configuration")
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    args = parser.parse_args(argv)
    config = load_config(args.config)
    for seed in config["seeds"] if args.seed is None else [args.seed]:
        fit(config, args.runs / f"{args.config.stem}-seed{seed}", seed)


if __name__ == "__main__":
    main()
