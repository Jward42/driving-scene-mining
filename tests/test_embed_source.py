import zipfile
from pathlib import Path

import pytest

from dsm.data.archives import ArchiveSpec, StaleExtractionError, sha256_of, unpack_one
from dsm.embed.source import ImageSourceError, describe_source


@pytest.fixture
def unpacked(tmp_path: Path) -> Path:
    archive = tmp_path / "images.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("100k/val/a.jpg", b"aaaa")
        zf.writestr("100k/val/b.jpg", b"bbbbbb")
    unpack_one(ArchiveSpec(archive.name, "images", sha256_of(archive)), tmp_path)
    return tmp_path / "images"


def test_source_names_the_archive_and_the_subtree_that_was_read(
    unpacked: Path, tmp_path: Path
) -> None:
    source = describe_source(unpacked / "100k" / "val", unpacked)
    assert source["images_archive_sha256"] == sha256_of(tmp_path / "images.zip")
    assert source["images_subdir"] == "100k/val"
    assert len(source["images_tree_sha256"]) == 64


def test_images_outside_the_verified_directory_are_refused(unpacked: Path, tmp_path: Path) -> None:
    # Same file names somewhere else: the marker of `unpacked` says nothing about them.
    elsewhere = tmp_path / "alternate" / "100k" / "val"
    elsewhere.mkdir(parents=True)
    (elsewhere / "a.jpg").write_bytes(b"other pixels")
    with pytest.raises(ImageSourceError, match="is not inside"):
        describe_source(elsewhere, unpacked)
    # A path that only looks inside is resolved first.
    with pytest.raises(ImageSourceError, match="is not inside"):
        describe_source(unpacked / ".." / "alternate" / "100k" / "val", unpacked)


def test_directory_that_changed_since_unpacking_is_refused(unpacked: Path) -> None:
    (unpacked / "100k" / "val" / "a.jpg").write_bytes(b"a different size")
    with pytest.raises(StaleExtractionError, match="changed since it was unpacked"):
        describe_source(unpacked / "100k" / "val", unpacked)
