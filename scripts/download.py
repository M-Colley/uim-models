"""Download the approved datasets of a manifest. Rerun the script to resume."""

import argparse
from pathlib import Path

from uim_models.data import data_dir, fetch, load_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("root", type=Path, nargs="?", default=data_dir())
    parser.add_argument("--only", nargs="*", help="dataset names; default: all approved")
    args = parser.parse_args()
    for dataset in load_manifest(args.manifest):
        if args.only and dataset.name not in args.only:
            continue
        if not dataset.approved:
            print(f"skip {dataset.name}: not approved")
            continue
        paths = fetch(dataset, args.root)
        print(f"{dataset.name}: {len(paths)} files verified")


if __name__ == "__main__":
    main()
