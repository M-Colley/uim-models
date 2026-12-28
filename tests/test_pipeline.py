import json
import runpy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import default_collate

from uim_models.evaluate import MEASURES
from uim_models.losses import cc
from uim_models.training import Module, fit, load_config, load_items, load_run
from uim_models.ueyes import make_split

ROOT = Path(__file__).parents[1]


def script(name):
    return runpy.run_path(str(ROOT / "scripts" / f"{name}.py"))["main"]


@pytest.mark.parametrize("path", sorted((ROOT / "configs").glob("*.toml")), ids=lambda p: p.stem)
def test_configs(path):
    assert len(load_config(path)["seeds"]) == 3


def test_search_shares_runs_with_the_chosen_settings(monkeypatch, tmp_path):
    runs = []

    def fit(config, run_dir, seed):
        runs.append((run_dir.name, config["lr"], seed))
        return 0.5

    monkeypatch.setattr("uim_models.training.fit", fit)
    config = tmp_path / "small.toml"
    lines = ['model = "importance"', "seeds = [1, 2]", "lr = 1e-3"]
    lines += [f'{key} = ""' for key in ("data", "split", "offsets")]
    config.write_text("\n".join([*lines, "[search]", "lr = [1e-4, 1e-3]"]), encoding="utf-8")
    script("train")(["--config", str(config)])
    chosen = runs.copy()
    assert chosen == [("small-lr0.001-seed1", 1e-3, 1), ("small-lr0.001-seed2", 1e-3, 2)]
    runs.clear()
    script("train")(["--config", str(config), "--search"])
    assert len(runs) == 4
    assert set(chosen) < set(runs)


@pytest.fixture
def small(ueyes_root, tmp_path):
    """Settings for a short training on the synthetic data."""
    split, offsets = tmp_path / "split.csv", tmp_path / "offsets.csv"
    make_split(ueyes_root, split)
    script("estimate_offsets")([f"--data={ueyes_root}", f"--split={split}", f"--out={offsets}"])
    return {
        "data": str(ueyes_root),
        "split": str(split),
        "offsets": str(offsets),
        "pretrained": False,
        "size": 56,
        "batch_size": 16,
        "epochs": 2,
    }


def test_training_stops_if_the_loss_is_not_finite(small, tmp_path):
    config = load_config(ROOT / "configs" / "umsi_dinov2.toml") | small | {"lr": 1e30}
    with pytest.raises(FloatingPointError, match="epoch 0"):
        fit(config, tmp_path / "run", seed=1)
    assert not (tmp_path / "run" / "done.json").exists()


def test_train_resume_predict_evaluate(small, ueyes_root, tmp_path, monkeypatch):
    split, offsets = small["split"], small["offsets"]
    config = load_config(ROOT / "configs" / "mdsem_dinov2.toml") | small
    run = tmp_path / "run"

    def interrupt(module):
        if module.current_epoch == 1:
            raise RuntimeError("power failure")

    with monkeypatch.context() as patch:
        patch.setattr(Module, "on_train_epoch_start", interrupt)
        with pytest.raises(RuntimeError, match="power failure"):
            fit(config, run, seed=1)
    val_cc = fit(config, run, seed=1)
    logs = [pd.read_csv(path) for path in sorted(run.glob("logs/*/metrics.csv"))]
    assert [set(log["epoch"]) for log in logs] == [{0}, {1}]
    assert val_cc == pytest.approx(pd.concat(logs)["val_cc"].max())
    assert fit(config, run, seed=1) == val_cc
    assert len(list(run.glob("logs/*"))) == 2
    with pytest.raises(ValueError, match="lr"):
        fit(config | {"lr": 1.0}, run, seed=1)
    record = json.loads(next(run.glob("logs/*/environment.json")).read_text(encoding="utf-8"))
    assert record["packages"]["timm"]

    torch.manual_seed(1)  # checkpoints omit the frozen encoder, which is random in this test
    module = load_run(run)
    batch = default_collate(load_items(ueyes_root, Path(split), Path(offsets), 56)["val"])
    with torch.no_grad():
        scores = cc(module(batch)[0], batch["heatmaps"], batch["mask"])
    assert scores.mean().item() == pytest.approx(val_cc, abs=1e-4)

    script("predict")([str(run)])
    predictions = run / "predictions" / "test"
    prediction = np.load(predictions / "7s" / "s0.npy")
    assert prediction.dtype == np.float16
    assert prediction.shape == (14, 28)
    assert prediction.max() == 1

    out = tmp_path / "results"
    script("evaluate")(
        [
            f"ours={predictions}",
            f"ours={predictions}",
            f"copy={predictions}",
            f"--data={ueyes_root}",
            f"--split={split}",
            f"--offsets={offsets}",
            "--reference=ours",
            f"--out={out}",
            "--resamples=500",
        ]
    )
    table = pd.read_csv(out / "results.csv")
    assert set(table["model"]) == {"ours", "copy", "center_bias", "category_mean", "noise_ceiling"}
    assert set(table["measure"]) == set(MEASURES)
    assert set(table["category"]) == {"all", "web", "desktop", "mobile", "poster"}
    assert set(table["duration"]) == {1, 3, 7}
    assert (table.loc[table["model"] == "copy", "diff"].dropna().abs() < 1e-6).all()
    assert (table.loc[table["model"] == "ours", "seeds"] == 2).all()
    assert (table.loc[table["model"] == "ours", "seed_sd"].dropna() == 0).all()
    row = table.query("model == 'center_bias' and category == 'all' and measure == 'CC'")
    assert (row["low"] < row["mean"]).all() and (row["mean"] < row["high"]).all()
    assert row["diff_low"].notna().all()
    assert "## Differences to ours" in (out / "results.md").read_text(encoding="utf-8")


def test_baselines_on_the_published_maps(ueyes_root, tmp_path):
    split, out = tmp_path / "split.csv", tmp_path / "results"
    make_split(ueyes_root, split)
    arguments = [f"--data={ueyes_root}", f"--split={split}", f"--out={out}"]
    script("evaluate")([*arguments, "--maps=published", "--resamples=500", "--subset=val"])
    table = pd.read_csv(out / "results.csv")
    assert set(table["model"]) == {"center_bias", "category_mean", "noise_ceiling"}
    assert set(table["duration"]) == {1, 3, 7}
