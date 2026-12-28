import hashlib
import zipfile
from dataclasses import replace

import pytest

from uim_models.data import DataFile, Dataset, fetch, load_manifest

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


def test_members_of_an_archive(tmp_path):
    archive = tmp_path / "a.zip"
    with zipfile.ZipFile(archive, "w") as z:
        for name in ("d/images/a.png", "d/images/b.png", "d/c.png", "__MACOSX/d/images/._a.png"):
            z.writestr(name, name * 10)
    item = DataFile(str(archive), "", archive.stat().st_size, members=("d/images/*.png",))
    dataset = Dataset("x", "CC0-1.0", "u", True, (item,))

    def run(**changes):
        return fetch(replace(dataset, files=(replace(item, **changes),)), tmp_path / "out")

    paths = run()
    assert [p.name for p in paths] == ["a.png", "b.png"]
    assert not (tmp_path / "out" / "x" / "d" / "c.png").exists()
    paths[0].write_text("interrupted")
    run()
    assert paths[0].read_text() == "d/images/a.png" * 10
    lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  d/images/{p.name}\n" for p in paths]
    run(sha256=hashlib.sha256("".join(lines).encode()).hexdigest())
    for changes, message in (
        ({"sha256": SHA}, "checksum"),
        ({"size": 1}, "size"),
        ({"members": ("d/none/*",)}, "no member"),
    ):
        with pytest.raises(ValueError, match=message):
            run(**changes)
