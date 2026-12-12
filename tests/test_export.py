import pytest
import torch
from safetensors.torch import load_file, safe_open

from uim_models.export import export_safetensors


def test_export_round_trip(tmp_path):
    state = {"w": torch.arange(6.0).reshape(2, 3)}
    meta = {"license": "MIT", "training_data": "none", "code_commit": "0"}
    digest = export_safetensors(state, tmp_path / "m.safetensors", meta)
    assert len(digest) == 64
    assert torch.equal(load_file(tmp_path / "m.safetensors")["w"], state["w"])
    with safe_open(tmp_path / "m.safetensors", "pt") as f:
        assert f.metadata()["license"] == "MIT"
    with pytest.raises(ValueError):
        export_safetensors(state, tmp_path / "n.safetensors", {"license": "MIT"})
