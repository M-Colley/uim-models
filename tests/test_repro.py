import json

import torch

from uim_models import repro
from uim_models.repro import seed_everything, write_environment


def test_seed_repeats_draws():
    seed_everything(7)
    a = torch.rand(4)
    seed_everything(7)
    assert torch.equal(a, torch.rand(4))


def test_environment_record(tmp_path, monkeypatch):
    path = tmp_path / "run" / "environment.json"
    write_environment(path)
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["packages"]["torch"]
    monkeypatch.setattr(repro, "_git", lambda *args: "a commit during the training")
    write_environment(path)
    assert json.loads(path.read_text(encoding="utf-8"))["git_commit"] == record["git_commit"]
