import json
import runpy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from uim_models.evaluate import MEASURES
from uim_models.training import fit, load_config
from uim_models.ueyes import make_split

ROOT = Path(__file__).parents[1]


def script(name):
    return runpy.run_path(str(ROOT / "scripts" / f"{name}.py"))["main"]


@pytest.mark.parametrize("path", sorted((ROOT / "configs").glob("*.toml")), ids=lambda p: p.stem)
def test_configs(path):
    assert len(load_config(path)["seeds"]) == 3


def test_train_resume_predict_evaluate(ueyes_root, tmp_path):
    config = load_config(ROOT / "configs" / "mdsem_dinov2.toml") | {
        "data": str(ueyes_root),
        "split": str(tmp_path / "split.csv"),
        "pretrained": False,
        "size": 56,
        "batch_size": 16,
        "num_workers": 0,
        "max_epochs": 1,
    }
    run = tmp_path / "run"
    last = run / "checkpoints" / "last.ckpt"
    fit(config, run, seed=1)
    first = torch.load(last, weights_only=True)["global_step"]
    fit(config | {"max_epochs": 2}, run, seed=1)
    assert torch.load(last, weights_only=True)["global_step"] == 2 * first
    assert (run / "checkpoints" / "best.ckpt").exists()
    with pytest.raises(ValueError, match="lr"):
        fit(config | {"lr": 1.0}, run, seed=1)
    assert len(list(run.glob("logs/*/metrics.csv"))) == 2
    record = json.loads(next(run.glob("logs/*/environment.json")).read_text(encoding="utf-8"))
    assert record["packages"]["timm"]

    script("predict")([str(run)])
    prediction = np.load(run / "predictions" / "7s" / "s0.npy")
    assert prediction.dtype == np.float16
    assert prediction.shape == (28, 56)
    assert prediction.max() == 1

    out = tmp_path / "results"
    script("evaluate")(
        [
            f"ours={run / 'predictions'}",
            f"copy={run / 'predictions'}",
            f"--data={ueyes_root}",
            f"--split={config['split']}",
            "--reference=ours",
            f"--out={out}",
            "--resamples=500",
        ]
    )
    table = pd.read_csv(out / "results.csv")
    assert set(table["model"]) == {"ours", "copy", "center_bias", "category_mean"}
    assert set(table["measure"]) == set(MEASURES)
    assert set(table["category"]) == {"all", "web", "desktop", "mobile", "poster"}
    assert set(table["duration"]) == {1, 3, 7}
    assert (table.loc[table["model"] == "copy", "diff"].dropna().abs() < 1e-6).all()
    row = table.query("model == 'center_bias' and category == 'all' and measure == 'CC'")
    assert (row["low"] < row["mean"]).all() and (row["mean"] < row["high"]).all()
    assert row["diff_low"].notna().all()
    assert "## Differences to ours" in (out / "results.md").read_text(encoding="utf-8")


def test_baselines_on_the_published_maps(ueyes_root, tmp_path):
    split, out = tmp_path / "split.csv", tmp_path / "results"
    make_split(ueyes_root, split)
    arguments = [f"--data={ueyes_root}", f"--split={split}", f"--out={out}"]
    script("evaluate")([*arguments, "--published", "--resamples=500"])
    table = pd.read_csv(out / "results.csv")
    assert set(table["model"]) == {"center_bias", "category_mean"}
    assert set(table["duration"]) == {1, 3, 7}
