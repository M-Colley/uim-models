import runpy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from uim_models.summary import MEASURES

ROOT = Path(__file__).parents[1]
write_tables = runpy.run_path(str(ROOT / "scripts/write_tables.py"))["main"]


def test_tables_of_the_documents_match_the_scores(monkeypatch):
    monkeypatch.chdir(ROOT)
    write_tables(["--check"])


def test_writes_and_checks_a_table(tmp_path):
    rng = np.random.default_rng(0)
    rows = pd.DataFrame(
        [("a", 1, 1, i, c) for i, c in enumerate("xxxyyy")]
        + [("b", 1, d, i, c) for d in (1, 7) for i, c in enumerate("xxxyyy")],
        columns=["model", "seed", "duration", "id", "category"],
    )
    scores = rows.assign(**{measure: rng.random(len(rows)) for measure in MEASURES})
    scores.to_csv(tmp_path / "scores.csv", index=False)
    empty = "Before.\n\n<!-- table: {} -->\n\nAfter.\n"
    text = empty.replace("After", "| old |\n\nAfter")
    document = tmp_path / "document.md"
    arguments = [str(document), "--scores", str(tmp_path / "scores.csv")]

    document.write_text(text.format("durations b a b:a"), encoding="utf-8")
    with pytest.raises(SystemExit, match="differs"):
        write_tables([*arguments, "--check"])
    write_tables(arguments)
    write_tables([*arguments, "--check"])
    lines = document.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "Before." and lines[-2:] == ["", "After."] and "| old |" not in lines
    assert lines[4] == "| Map | 1 s | 7 s |"
    means = scores.groupby(["model", "duration"])["CC"].mean()
    b, a, difference = (line.strip("| ").split(" | ") for line in lines[6:9])
    assert [b[0], a[0], difference[0]] == ["b", "a", "b minus a"]
    assert np.isclose(float(b[2].split()[0]), means["b", 7], atol=6e-4)
    assert np.isclose(float(difference[1].split()[0]), means["b", 1] - means["a", 1], atol=6e-4)
    assert len(a) == 2  # no scores at 7 s

    document.write_text(empty.format("measures a b"), encoding="utf-8")
    write_tables(arguments)
    write_tables([*arguments, "--check"])
    lines = document.read_text(encoding="utf-8").splitlines()
    assert lines[-2:] == ["", "After."]
    assert [line.split(" | ")[0] for line in lines[6:9]] == ["| 1 s", "| 1 s", ""]

    document.write_text(text.format("categories b a"), encoding="utf-8")
    write_tables(arguments)
    lines = document.read_text(encoding="utf-8").splitlines()
    assert [line.split(" | ")[1] for line in lines[6:10]] == ["x", "y", "x", "y"]

    document.write_text(text.format("measures c"), encoding="utf-8")
    with pytest.raises(ValueError, match="no scores of"):
        write_tables(arguments)
