"""Dataset manifests and checksum-verified downloads that resume after interruption."""

import hashlib
import os
import tomllib
import zipfile
from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path

import fsspec
import pooch

# Read-ahead for archives: a few large range requests instead of one per member.
_BLOCK_SIZE = 2**24
_PROCESSORS = {"zip": pooch.Unzip, "tar": pooch.Untar}


@dataclass(frozen=True)
class DataFile:
    """
    One file of a dataset.

    With `members`, only the files of a remote ZIP archive that match these
    patterns are downloaded. `sha256` is then their `listing_sha256`. It is
    empty until the first download, which prints it.
    """

    url: str
    sha256: str
    size: int
    extract: str | None = None
    members: tuple[str, ...] = ()


@dataclass(frozen=True)
class Dataset:
    name: str
    license: str
    license_url: str
    approved: bool
    files: tuple[DataFile, ...]


def data_dir() -> Path:
    """Directory of all datasets: the environment variable `UIM_MODELS_DATA` or `data`."""
    return Path(os.environ.get("UIM_MODELS_DATA", "data"))


def load_manifest(path: Path) -> list[Dataset]:
    """Read `[[dataset]]` entries from a TOML manifest and validate the checksums."""
    with path.open("rb") as f:
        raw = tomllib.load(f)
    datasets = []
    for entry in raw.get("dataset", []):
        files = tuple(
            DataFile(**item | {"members": tuple(item.get("members", ()))})
            for item in entry.get("file", [])
        )
        for item in files:
            if item.members and not item.sha256:
                continue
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


def listing_sha256(root: Path, names: Iterable[str]) -> str:
    """SHA-256 of the lines `<sha256>  <name>`, sorted by name, as `sha256sum` prints them."""
    listing = hashlib.sha256()
    for name in sorted(names):
        with (root / name).open("rb") as f:
            line = f"{hashlib.file_digest(f, 'sha256').hexdigest()}  {name}\n"
        listing.update(line.encode())
    return listing.hexdigest()


def _fetch_members(item: DataFile, target: Path) -> list[Path]:
    """
    Extract the matching members of a remote ZIP archive with range requests.

    `zipfile` checks the CRC-32 of each member. Members that exist with the
    right size are skipped, so a second run resumes.
    """
    with fsspec.open(item.url, block_size=_BLOCK_SIZE, cache_type="readahead") as remote:
        size = remote.seek(0, os.SEEK_END)
        if size != item.size:
            raise ValueError(f"{item.url} has a size of {size} bytes, not {item.size}")
        with zipfile.ZipFile(remote) as archive:
            infos = archive.infolist()
            for pattern in item.members:
                if not any(fnmatchcase(m.filename, pattern) for m in infos):
                    raise ValueError(f"{item.url} has no member that matches {pattern!r}")
            wanted = [m for m in infos if any(fnmatchcase(m.filename, p) for p in item.members)]
            for member in sorted(wanted, key=lambda m: m.header_offset):
                path = target / member.filename
                if not path.exists() or path.stat().st_size != member.file_size:
                    archive.extract(member, target)
    names = [m.filename for m in wanted]
    actual = listing_sha256(target, names)
    if not item.sha256:
        print(f'{item.url}: add sha256 = "{actual}" to the manifest')
    elif actual != item.sha256:
        raise ValueError(f"{item.url}: the members have the checksum {actual}, not {item.sha256}")
    return [target / name for name in names]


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
        if item.members:
            paths.extend(_fetch_members(item, target))
            continue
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
