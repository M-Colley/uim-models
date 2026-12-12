"""Dataset manifests and checksum-verified downloads that resume after interruption."""

import tomllib
from dataclasses import dataclass
from pathlib import Path

import pooch

_PROCESSORS = {"zip": pooch.Unzip, "tar": pooch.Untar}


@dataclass(frozen=True)
class DataFile:
    url: str
    sha256: str
    size: int
    extract: str | None = None


@dataclass(frozen=True)
class Dataset:
    name: str
    license: str
    license_url: str
    approved: bool
    files: tuple[DataFile, ...]


def load_manifest(path: Path) -> list[Dataset]:
    """Read `[[dataset]]` entries from a TOML manifest and validate the checksums."""
    with path.open("rb") as f:
        raw = tomllib.load(f)
    datasets = []
    for entry in raw.get("dataset", []):
        files = tuple(DataFile(**item) for item in entry.get("file", []))
        for item in files:
            if len(item.sha256) != 64 or any(c not in "0123456789abcdef" for c in item.sha256):
                raise ValueError(f"{entry['name']}: {item.url} needs a lowercase SHA-256")
            if item.extract is not None and item.extract not in _PROCESSORS:
                raise ValueError(f"{entry['name']}: unknown extract mode {item.extract!r}")
        datasets.append(
            Dataset(
                name=entry["name"],
                license=entry["license"],
                license_url=entry["license_url"],
                approved=bool(entry.get("approved", False)),
                files=files,
            )
        )
    return datasets


def fetch(dataset: Dataset, root: Path) -> list[Path]:
    """
    Download and verify the files of an approved dataset into `root/<name>`.

    Files that exist with the right checksum are skipped, so a second run
    resumes with the first missing file.
    """
    if not dataset.approved:
        raise PermissionError(f"{dataset.name} is not approved in the manifest")
    target = root / dataset.name
    paths: list[Path] = []
    for item in dataset.files:
        processor = _PROCESSORS[item.extract]() if item.extract else None
        out = pooch.retrieve(
            item.url,
            known_hash=f"sha256:{item.sha256}",
            path=target,
            processor=processor,
            progressbar=False,
        )
        paths.extend(Path(p) for p in (out if isinstance(out, list) else [out]))
    return paths
