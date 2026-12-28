"""
Write the result tables of the documents from the scores of the test images.

A comment such as `<!-- table: measures umsi_dinov2 umsi_dinov2:m9 -->` marks each table.
`umsi_dinov2` stands for the scores of this model and `umsi_dinov2:m9` for its difference
to m9. The kinds are `measures` (all measures), `durations` (CC, one column per duration),
and `categories` (CC in each category). `--check` changes nothing and fails if a table
differs from the scores.
"""

import argparse
import re
from pathlib import Path

import pandas as pd

from uim_models.summary import MEASURES, cells, markdown_table, summarize

MARK = re.compile(r"(<!-- table: (\w+) (.+) -->\n\n)(?:\|.*\n)*\n?")
LAYOUTS = {  # kind: rows and columns
    "measures": (["duration", "entry"], "measure"),
    "durations": (["entry"], "duration"),
    "categories": (["duration", "category"], "entry"),
}
NAMES = {
    "duration": "Duration",
    "entry": "Map",
    "category": "Category",
    "AUC_Judd": "AUC-Judd",
    "umsi_dinov2": "`umsi_dinov2`",
    "umsi_resnet50": "`umsi_resnet50`",
    "mdsem_dinov2": "`mdsem_dinov2`",
    "m9_adapted": "m9, adapted",
    "m30_0.5s": "m30, 0.5 s map",
    "m30_3s": "m30, 3 s map",
    "m30_3s_adapted": "m30, 3 s map, adapted",
    "m30_5s": "m30, 5 s map",
    "category_mean": "mean map of the category",
    "center_bias": "centered Gaussian",
    "noise_ceiling": "noise ceiling",
}


def table(kind: str, entries: list[str], summary: pd.DataFrame) -> str:
    rows, columns = LAYOUTS[kind]
    data = summary[summary["entry"].isin(entries)]
    if missing := set(entries) - set(data["entry"]):
        raise ValueError(f"no scores of {sorted(missing)}")
    data = data[(data["category"] == "all") == (kind != "categories")]
    if kind != "measures":
        data = data[data["measure"] == "CC"]
    if kind != "durations":  # only the durations of the first entry
        first = data.loc[data["entry"] == entries[0], "duration"]
        data = data[data["duration"].isin(first)]
    # Categories keep the order of the marker and of `MEASURES`.
    data = data.assign(
        entry=pd.Categorical(data["entry"], entries),
        measure=pd.Categorical(data["measure"], MEASURES),
    )
    wide = data.pivot(index=rows, columns=columns, values="cell").fillna("")
    lines = [[*rows, *wide.columns], *wide.astype(object).reset_index().to_numpy()]
    header, *body = [[label(value) for value in line] for line in lines]
    return markdown_table(header, body)


def label(value: str | int) -> str:
    if not isinstance(value, str):
        return f"{value} s"
    return " minus ".join(NAMES.get(part, part) for part in value.split(":"))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    documents = [*sorted(Path("docs").glob("*.md")), *sorted(Path("model_cards").glob("*.md"))]
    parser.add_argument("documents", nargs="*", type=Path, default=documents)
    parser.add_argument("--scores", type=Path, default=Path("scores/ueyes_test.csv"))
    parser.add_argument("--check", action="store_true", help="only compare")
    args = parser.parse_args(argv)
    texts = {path: path.read_text(encoding="utf-8") for path in args.documents}
    marks = MARK.finditer("\n".join(texts.values()))
    entries = [entry for mark in marks for entry in mark[3].split()]
    references = sorted({entry.partition(":")[2] for entry in entries} - {""})
    summary = summarize(pd.read_csv(args.scores), references)
    summary["entry"] = (summary["model"] + ":" + summary["reference"]).str.removesuffix(":")
    summary["cell"] = cells(summary)
    for path, text in texts.items():
        new = MARK.sub(lambda m: m[1] + table(m[2], m[3].split(), summary) + "\n\n", text)
        if new == text:
            continue
        if args.check:
            raise SystemExit(f"{path} differs from {args.scores}, run scripts/write_tables.py")
        path.write_text(new, encoding="utf-8", newline="\n")
        print(f"{path}: updated")


if __name__ == "__main__":
    main()
