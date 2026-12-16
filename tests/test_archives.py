import fcntl
import io
import json
import os
import stat
import tarfile
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import BinaryIO

import pytest

from dsm.data import archives
from dsm.data.archives import (
    MARKER_FORMAT,
    MARKER_NAME,
    ArchiveSpec,
    ExtractionInProgressError,
    StaleExtractionError,
    UnsafeArchiveError,
    is_safe_member,
    read_marker,
    safe_extract,
    sha256_of,
    unpack_one,
)

Maker = Callable[[Path, dict[str, bytes]], Path]


def make_zip(path: Path, members: dict[str, bytes]) -> Path:
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    return path


def make_tgz(path: Path, members: dict[str, bytes]) -> Path:
    with tarfile.open(path, "w:gz") as tf:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return path


MAKERS = pytest.mark.parametrize("maker", [make_zip, make_tgz])


@pytest.mark.parametrize(
    ("name", "safe"),
    [
        ("labels/100k/val/a.json", True),
        ("a.json", True),
        ("", False),
        ("/etc/passwd", False),
        ("../outside.txt", False),
        ("labels/../../outside.txt", False),
        ("labels\\..\\..\\outside.txt", False),
        ("C:\\images\\a.jpg", False),
        ("C:images\\a.jpg", False),
        ("\\rooted\\a.jpg", False),
        ("\\\\host\\share\\a.jpg", False),
    ],
)
def test_is_safe_member(name: str, safe: bool) -> None:
    assert is_safe_member(name) is safe


@MAKERS
def test_extracts_into_a_new_directory_with_marker(tmp_path: Path, maker: Maker) -> None:
    archive = maker(tmp_path / "a.bin", {"d/x.txt": b"x", "d/y.txt": b"yy"})
    dest = tmp_path / "out"
    assert safe_extract(archive, dest) == 2
    assert (dest / "d/x.txt").read_bytes() == b"x"
    assert (dest / "d/y.txt").read_bytes() == b"yy"
    marker = read_marker(dest)
    assert marker is not None
    assert (marker.format, marker.source_sha256) == (MARKER_FORMAT, sha256_of(archive))
    assert (marker.inventory.files, marker.inventory.bytes) == (2, 3)
    assert marker.inventory == archives.take_inventory(dest)
    assert not (tmp_path / "out.partial").exists()


@MAKERS
def test_refuses_existing_destination(tmp_path: Path, maker: Maker) -> None:
    archive = maker(tmp_path / "a.bin", {"x.txt": b"x"})
    dest = tmp_path / "out"
    dest.mkdir()
    with pytest.raises(FileExistsError):
        safe_extract(archive, dest)


@MAKERS
def test_refuses_path_traversal_and_leaves_nothing_behind(tmp_path: Path, maker: Maker) -> None:
    archive = maker(tmp_path / "a.bin", {"ok.txt": b"ok", "../escaped.txt": b"bad"})
    dest = tmp_path / "sandbox" / "out"
    with pytest.raises(UnsafeArchiveError):
        safe_extract(archive, dest)
    assert not dest.exists()
    # Only the lock file may remain: no extracted data, no staging directory.
    assert [p.name for p in (tmp_path / "sandbox").iterdir()] == ["out.lock"]


@MAKERS
def test_refuses_duplicate_member_paths(tmp_path: Path, maker: Maker) -> None:
    path = tmp_path / "a.bin"
    if maker is make_zip:
        with pytest.warns(UserWarning, match="Duplicate name"), zipfile.ZipFile(path, "w") as zf:
            zf.writestr("x.txt", b"first")
            zf.writestr("x.txt", b"second")
    else:
        with tarfile.open(path, "w:gz") as tf:
            for data in (b"first", b"second"):
                info = tarfile.TarInfo("x.txt")
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
    with pytest.raises(UnsafeArchiveError, match="duplicate"):
        safe_extract(path, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_refuses_tar_symlink_before_writing_anything(tmp_path: Path) -> None:
    path = tmp_path / "a.tgz"
    with tarfile.open(path, "w:gz") as tf:
        info = tarfile.TarInfo("regular.txt")
        info.size = 2
        tf.addfile(info, io.BytesIO(b"ok"))
        link = tarfile.TarInfo("link")
        link.type = tarfile.SYMTYPE
        link.linkname = "/etc/passwd"
        tf.addfile(link)
    with pytest.raises(UnsafeArchiveError, match="not a file or directory"):
        safe_extract(path, tmp_path / "out")
    assert not (tmp_path / "out").exists()
    assert not (tmp_path / "out.partial").exists()


def test_refuses_zip_symlink_entry(tmp_path: Path) -> None:
    path = tmp_path / "a.zip"
    with zipfile.ZipFile(path, "w") as zf:
        info = zipfile.ZipInfo("link")
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(info, "/etc/passwd")
    with pytest.raises(UnsafeArchiveError, match="not a file or directory"):
        safe_extract(path, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_interrupted_extraction_leaves_no_directory_and_can_be_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = make_zip(tmp_path / "a.zip", {"x.txt": b"x"})
    dest = tmp_path / "out"

    def explode(_source: object, _archive: Path, target: Path) -> int:
        (target / "half-written.txt").write_text("partial")
        raise KeyboardInterrupt

    monkeypatch.setattr(archives, "_extract_zip", explode)
    with pytest.raises(KeyboardInterrupt):
        safe_extract(archive, dest)
    assert not dest.exists()
    assert not (tmp_path / "out.partial").exists()

    monkeypatch.undo()
    assert safe_extract(archive, dest) == 1
    assert (dest / "x.txt").read_bytes() == b"x"


def test_leftover_partial_directory_is_replaced(tmp_path: Path) -> None:
    archive = make_zip(tmp_path / "a.zip", {"x.txt": b"x"})
    leftover = tmp_path / "out.partial"
    leftover.mkdir()
    (leftover / "junk.txt").write_text("from a crashed run")
    safe_extract(archive, tmp_path / "out")
    assert not leftover.exists()
    assert not (tmp_path / "out" / "junk.txt").exists()


@MAKERS
def test_refuses_member_with_the_reserved_marker_name(tmp_path: Path, maker: Maker) -> None:
    archive = maker(tmp_path / "a.bin", {"x.txt": b"x", MARKER_NAME: b"forged"})
    with pytest.raises(UnsafeArchiveError, match="reserved"):
        safe_extract(archive, tmp_path / "out")
    assert not (tmp_path / "out").exists()


@MAKERS
def test_refuses_member_below_the_reserved_marker_name(tmp_path: Path, maker: Maker) -> None:
    # No member is called like the marker, but extracting this would create the marker's
    # path as a directory.
    archive = maker(tmp_path / "a.bin", {f"{MARKER_NAME}/child.txt": b"x"})
    with pytest.raises(UnsafeArchiveError, match="reserved"):
        safe_extract(archive, tmp_path / "out")
    assert not (tmp_path / "out").exists()


@MAKERS
def test_refuses_file_where_another_member_needs_a_directory(tmp_path: Path, maker: Maker) -> None:
    archive = maker(tmp_path / "a.bin", {"a": b"file", "a/b.txt": b"child"})
    with pytest.raises(UnsafeArchiveError, match="needs 'a' to be a directory"):
        safe_extract(archive, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_checksum_is_verified_on_the_handle_that_is_extracted(tmp_path: Path) -> None:
    archive = make_zip(tmp_path / "a.zip", {"x.txt": b"x"})
    with pytest.raises(ValueError, match="does not match recorded"):
        safe_extract(archive, tmp_path / "out", expected_sha256="0" * 64)
    assert not (tmp_path / "out").exists()
    assert safe_extract(archive, tmp_path / "out", expected_sha256=sha256_of(archive)) == 1


@MAKERS
def test_path_replaced_after_hashing_does_not_change_what_is_extracted(
    tmp_path: Path, maker: Maker, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = maker(tmp_path / "a.bin", {"x.txt": b"verified"})
    expected = sha256_of(archive)
    other = maker(tmp_path / "other.bin", {"x.txt": b"swapped in"})
    real_hash = archives._sha256_of_handle

    def hash_then_swap(fh: BinaryIO) -> str:
        digest = real_hash(fh)
        os.replace(other, archive)  # the path now names a different archive
        return digest

    monkeypatch.setattr(archives, "_sha256_of_handle", hash_then_swap)
    safe_extract(archive, tmp_path / "out", expected_sha256=expected)
    assert (tmp_path / "out/x.txt").read_bytes() == b"verified"
    marker = read_marker(tmp_path / "out")
    assert marker is not None and marker.source_sha256 == expected


def test_second_extractor_is_refused_while_the_first_holds_the_lock(tmp_path: Path) -> None:
    archive = make_zip(tmp_path / "a.zip", {"x.txt": b"x"})
    dest = tmp_path / "out"
    in_flight = tmp_path / "out.partial"
    in_flight.mkdir()
    (in_flight / "half.txt").write_text("the first run is still writing this")
    # Stand in for a first extractor that is mid-way: it holds the lock on the destination.
    with open(tmp_path / "out.lock", "w") as first:
        fcntl.flock(first, fcntl.LOCK_EX)
        with pytest.raises(ExtractionInProgressError):
            safe_extract(archive, dest)
        with pytest.raises(ExtractionInProgressError):
            unpack_one(ArchiveSpec(archive.name, "out", sha256_of(archive)), tmp_path)
        # The second caller touched neither the destination nor the first one's staging dir.
        assert not dest.exists()
        assert (in_flight / "half.txt").exists()
    assert safe_extract(archive, dest) == 1  # lock released: proceeds and clears the leftover
    assert not in_flight.exists()


def test_rejects_non_archive(tmp_path: Path) -> None:
    path = tmp_path / "plain.txt"
    path.write_text("not an archive")
    with pytest.raises(ValueError, match="neither a zip nor a tar"):
        safe_extract(path, tmp_path / "out")


def test_sha256_matches_known_value(tmp_path: Path) -> None:
    path = tmp_path / "f"
    path.write_bytes(b"abc")
    assert sha256_of(path) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def spec_for(archive: Path, unpack_to: str = "out") -> ArchiveSpec:
    return ArchiveSpec(archive.name, unpack_to, sha256_of(archive))


def test_unpack_one_is_idempotent(tmp_path: Path) -> None:
    archive = make_zip(tmp_path / "a.zip", {"x.txt": b"x"})
    spec = spec_for(archive)
    assert unpack_one(spec, tmp_path) == "unpacked"
    assert unpack_one(spec, tmp_path) == "up to date"


def test_unpack_one_rejects_wrong_checksum_without_extracting(tmp_path: Path) -> None:
    archive = make_zip(tmp_path / "a.zip", {"x.txt": b"x"})
    with pytest.raises(ValueError, match="does not match recorded"):
        unpack_one(ArchiveSpec(archive.name, "out", "0" * 64), tmp_path)
    assert not (tmp_path / "out").exists()


def test_unpack_one_refuses_directory_from_a_different_archive(tmp_path: Path) -> None:
    old = make_zip(tmp_path / "a.zip", {"x.txt": b"old"})
    unpack_one(spec_for(old), tmp_path)
    new = make_zip(tmp_path / "a.zip", {"x.txt": b"new contents"})
    with pytest.raises(StaleExtractionError):
        unpack_one(spec_for(new), tmp_path)
    assert (tmp_path / "out" / "x.txt").read_bytes() == b"old"  # nothing was deleted


@pytest.mark.parametrize(
    "damage", ["delete", "truncate", "add", "rename", "swap", "file_to_link", "dir_to_link"]
)
def test_unpack_one_refuses_directory_whose_contents_changed(tmp_path: Path, damage: str) -> None:
    members = {"d/x.txt": b"xxxx", "d/y.txt": b"yy", "d/z.txt": b"zzzz", "e/w.txt": b"w"}
    archive = make_zip(tmp_path / "a.zip", members)
    spec = spec_for(archive)
    unpack_one(spec, tmp_path)
    d = tmp_path / "out/d"
    if damage == "delete":
        os.remove(d / "x.txt")
    elif damage == "truncate":
        (d / "x.txt").write_bytes(b"x")
    elif damage == "add":
        (d / "extra.txt").write_bytes(b"")
    elif damage == "rename":  # same number of files, same total size
        os.rename(d / "x.txt", d / "renamed.txt")
    elif damage == "swap":  # delete one file, copy an equal-sized one under a new name
        os.remove(d / "x.txt")
        (d / "copy.txt").write_bytes((d / "z.txt").read_bytes())
    elif damage == "file_to_link":
        os.remove(d / "x.txt")
        os.symlink(d / "z.txt", d / "x.txt")
    else:
        elsewhere = tmp_path / "elsewhere"
        os.rename(tmp_path / "out/e", elsewhere)
        os.symlink(elsewhere, tmp_path / "out/e")
    with pytest.raises(StaleExtractionError, match="changed since it was unpacked"):
        unpack_one(spec, tmp_path)


def test_unpack_one_refuses_marker_written_under_older_rules(tmp_path: Path) -> None:
    archive = make_zip(tmp_path / "a.zip", {"x.txt": b"x"})
    spec = spec_for(archive)
    unpack_one(spec, tmp_path)
    marker_path = tmp_path / "out" / MARKER_NAME
    raw = json.loads(marker_path.read_text())
    marker_path.write_text(json.dumps(raw | {"format": MARKER_FORMAT - 1}))
    with pytest.raises(StaleExtractionError, match="current format"):
        unpack_one(spec, tmp_path)


def test_unpack_one_rechecks_the_archive_even_when_the_directory_exists(tmp_path: Path) -> None:
    archive = make_zip(tmp_path / "a.zip", {"x.txt": b"x"})
    spec = spec_for(archive)
    unpack_one(spec, tmp_path)
    make_zip(archive, {"x.txt": b"replaced after unpacking"})
    with pytest.raises(ValueError, match="does not match recorded"):
        unpack_one(spec, tmp_path)


def test_unreadable_marker_counts_as_no_marker(tmp_path: Path) -> None:
    archive = make_zip(tmp_path / "a.zip", {"x.txt": b"x"})
    spec = spec_for(archive)
    unpack_one(spec, tmp_path)
    (tmp_path / "out" / MARKER_NAME).write_text("not json")
    assert read_marker(tmp_path / "out") is None
    with pytest.raises(StaleExtractionError, match="unknown"):
        unpack_one(spec, tmp_path)


def test_unpack_one_refuses_directory_without_marker(tmp_path: Path) -> None:
    archive = make_zip(tmp_path / "a.zip", {"x.txt": b"x"})
    (tmp_path / "out").mkdir()
    with pytest.raises(StaleExtractionError, match="unknown"):
        unpack_one(spec_for(archive), tmp_path)


def test_verified_marker_names_the_archive_of_an_intact_directory(tmp_path: Path) -> None:
    archive = make_zip(tmp_path / "a.zip", {"x.txt": b"x", "d/y.txt": b"yy"})
    spec = spec_for(archive)
    unpack_one(spec, tmp_path)
    marker = archives.verified_marker(tmp_path / "out")
    assert marker.source_sha256 == spec.sha256 and marker.inventory.files == 2

    (tmp_path / "out" / "d" / "y.txt").write_bytes(b"changed size")
    with pytest.raises(StaleExtractionError, match="changed since it was unpacked"):
        archives.verified_marker(tmp_path / "out")
    with pytest.raises(StaleExtractionError, match="no marker"):
        archives.verified_marker(tmp_path)
