"""Export trained weights as safetensors with license metadata."""

import hashlib
from pathlib import Path


def export_safetensors(state_dict: dict, path: Path, metadata: dict[str, str]) -> str:
    """
    Write the weights and return their SHA-256 for `uim.weights`.

    Models with the ResNet-50 encoder are refused: its ImageNet weights are for
    research only.
    """
    from safetensors.torch import save_file

    if any(key.split(".")[-1] == "research_only" for key in state_dict):
        raise ValueError("models with the ResNet-50 encoder are for research only")
    required = {"license", "training_data", "code_commit"}
    missing = required - metadata.keys()
    if missing:
        raise ValueError(f"metadata misses {sorted(missing)}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tensors = {k: v.detach().cpu().contiguous() for k, v in state_dict.items()}
    save_file(tensors, str(path), metadata=metadata)
    return hashlib.sha256(path.read_bytes()).hexdigest()
