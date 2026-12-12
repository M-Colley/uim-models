import hashlib

import pytest

from uim_models.data import fetch, load_manifest

SHA = hashlib.sha256(b"x").hexdigest()


def write(tmp_path, body):
    path = tmp_path / "m.toml"
    path.write_text(body, encoding="utf-8")
    return path


def test_manifest_and_unapproved_dataset(tmp_path):
    path = write(
        tmp_path,
        f'[[dataset]]\nname = "d"\nlicense = "CC0-1.0"\nlicense_url = "u"\n'
        f'[[dataset.file]]\nurl = "https://example.org/x"\nsha256 = "{SHA}"\nsize = 1\n',
    )
    (dataset,) = load_manifest(path)
    assert not dataset.approved
    assert dataset.files[0].size == 1
    with pytest.raises(PermissionError):
        fetch(dataset, tmp_path)


def test_bad_checksum(tmp_path):
    path = write(
        tmp_path,
        '[[dataset]]\nname = "d"\nlicense = "CC0-1.0"\nlicense_url = "u"\n'
        '[[dataset.file]]\nurl = "https://example.org/x"\nsha256 = "abc"\nsize = 1\n',
    )
    with pytest.raises(ValueError, match="SHA-256"):
        load_manifest(path)


def test_repository_manifest_parses():
    from pathlib import Path

    load_manifest(Path(__file__).parents[1] / "manifests" / "datasets.toml")
