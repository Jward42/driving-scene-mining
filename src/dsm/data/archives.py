"""Unpack downloaded dataset archives defensively.

Downloaded archives are untrusted input. The rules:

- Every member is inspected before anything is written. Only regular files and directories
  are accepted, with relative paths that stay inside the target on both POSIX and Windows.
  No two members may map to the same path, no file may sit where another member needs a
  directory, and the name of the marker file is reserved.
- The archive is opened once. The checksum is computed and the members are extracted
  through the same open file, so the bytes that were verified are the bytes that are
  unpacked even if the path is replaced in the meantime.
- Extraction is transactional: members go into a temporary sibling directory that is renamed
  into place only after everything succeeded. A crash or a rejected archive leaves no
  directory behind that could later be mistaken for a complete one.
- One process at a time per destination, enforced with an advisory file lock.
- A finished directory carries a marker with the SHA-256 of the archive it came from and
  an inventory of what was extracted: the number of files, their total size, and a digest
  over every relative path with its type and size. A directory is reused only if the
  archive still has that checksum and the directory still has that inventory.

Scope: POSIX only (``fcntl``), and the destination is assumed to be a case-sensitive file
system, so two members whose names differ only in case are two files. The inventory catches
missing, extra, renamed, resized and replaced-by-a-link entries. It does not read file
contents, so it does not catch a same-size edit; that is what the DVC hash of the directory
is for. Opening the archive once protects against the path being replaced during a run, not
against another program overwriting the same file in place.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import tarfile
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import BinaryIO

from dsm.locking import LockHeldError, exclusive_lock

#: Written into each unpacked directory: source checksum and inventory, as JSON.
MARKER_NAME = ".extraction.json"
#: Bumped whenever the rules of extraction or the meaning of the marker change, so that a
#: directory produced under older rules is not taken for one produced under the current ones.
MARKER_FORMAT = 2


class UnsafeArchiveError(ValueError):
    """An archive contains a member that must not be extracted."""


class StaleExtractionError(RuntimeError):
    """An existing directory is not what the archive it is being reused for would produce."""


class ExtractionInProgressError(RuntimeError):
    """Another process holds the lock on the destination."""


def _sha256_of_handle(fh: BinaryIO, chunk_bytes: int = 1 << 20) -> str:
    fh.seek(0)
    digest = hashlib.sha256()
    while chunk := fh.read(chunk_bytes):
        digest.update(chunk)
    fh.seek(0)
    return digest.hexdigest()


def sha256_of(path: Path) -> str:
    with open(path, "rb") as fh:
        return _sha256_of_handle(fh)


@dataclass(frozen=True)
class Inventory:
    """What a directory tree contains, without reading file contents."""

    files: int
    bytes: int
    #: SHA-256 over the sorted ``path NUL type NUL size`` lines of every file and link.
    tree_sha256: str


@dataclass(frozen=True)
class Marker:
    """What the marker file of an unpacked directory records."""

    format: int
    source_sha256: str
    inventory: Inventory


def take_inventory(root: Path) -> Inventory:
    """Describe the tree under ``root``, the marker itself excluded.

    Symbolic links are recorded as links and never followed. Extraction creates none, so a
    link that appears later changes the digest like any other difference.
    """
    lines: list[str] = []
    files = total = 0
    for dirpath, dirnames, filenames in os.walk(root):
        relative_dir = os.path.relpath(dirpath, root)
        for name in dirnames:
            full = os.path.join(dirpath, name)
            if os.path.islink(full):
                lines.append(f"{os.path.normpath(os.path.join(relative_dir, name))}\0l\0")
        for name in filenames:
            if name == MARKER_NAME and relative_dir == ".":
                continue
            full = os.path.join(dirpath, name)
            relative = os.path.normpath(os.path.join(relative_dir, name))
            info = os.lstat(full)
            if stat.S_ISREG(info.st_mode):
                files += 1
                total += info.st_size
                lines.append(f"{relative}\0f\0{info.st_size}")
            else:
                lines.append(f"{relative}\0l\0")
    digest = hashlib.sha256("\n".join(sorted(lines)).encode("utf-8", "surrogateescape"))
    return Inventory(files=files, bytes=total, tree_sha256=digest.hexdigest())


def read_marker(directory: Path) -> Marker | None:
    """Return the marker of ``directory``, or ``None`` if it is missing or unreadable."""
    try:
        raw = json.loads((directory / MARKER_NAME).read_text(encoding="utf-8"))
        inv = raw["inventory"]
        return Marker(
            format=int(raw["format"]),
            source_sha256=str(raw["source_sha256"]),
            inventory=Inventory(int(inv["files"]), int(inv["bytes"]), str(inv["tree_sha256"])),
        )
    except (OSError, ValueError, KeyError, TypeError):
        return None


@contextmanager
def _destination_lock(dest: Path) -> Iterator[None]:
    """Hold the lock of ``dest``; fail at once if another process has it."""
    try:
        with exclusive_lock(dest.with_name(dest.name + ".lock")):
            yield
    except LockHeldError as exc:
        raise ExtractionInProgressError(f"another process is working on {dest}") from exc


def is_safe_member(name: str) -> bool:
    """True if ``name`` is a relative path that stays inside the extraction directory.

    Checked under both POSIX and Windows rules, so that ``C:\\x``, ``\\\\host\\share`` and
    backslash traversal are rejected even when unpacking on Linux.
    """
    if not name or "\x00" in name:
        return False
    posix = PurePosixPath(name.replace("\\", "/"))
    windows = PureWindowsPath(name)
    if posix.is_absolute() or windows.is_absolute() or windows.drive or windows.root:
        return False
    return ".." not in posix.parts and ".." not in windows.parts


def _normalised(name: str) -> str:
    return PurePosixPath(name.replace("\\", "/")).as_posix().rstrip("/")


def _check_members(archive: Path, members: list[tuple[str, bool]]) -> None:
    """Vet ``(name, is_directory)`` pairs before anything is written."""
    unsafe = [name for name, _ in members if not is_safe_member(name)]
    if unsafe:
        raise UnsafeArchiveError(f"{archive}: unsafe member paths, e.g. {unsafe[:3]}")
    seen: set[str] = set()
    files: set[str] = set()
    for name, is_dir in members:
        key = _normalised(name)
        if PurePosixPath(key).parts[:1] == (MARKER_NAME,):
            raise UnsafeArchiveError(f"{archive}: member uses the reserved name {MARKER_NAME!r}")
        if key in seen:
            raise UnsafeArchiveError(f"{archive}: duplicate member path {name!r}")
        seen.add(key)
        if not is_dir:
            files.add(key)
    for key in seen:
        for parent in PurePosixPath(key).parents:
            if parent.as_posix() in files:
                raise UnsafeArchiveError(
                    f"{archive}: {key!r} needs {parent.as_posix()!r} to be a directory, "
                    "but it is a file member"
                )


def _extract_zip(source: BinaryIO, archive: Path, target: Path) -> int:
    with zipfile.ZipFile(source) as zf:
        infos = zf.infolist()
        _check_members(archive, [(i.filename, i.is_dir()) for i in infos])
        for info in infos:
            # The upper 16 bits hold the Unix mode when the archive was made on Unix. Many
            # writers leave the file-type bits empty; only an explicit non-file type (such
            # as a symlink) is refused.
            file_type = stat.S_IFMT(info.external_attr >> 16)
            if file_type not in (0, stat.S_IFREG, stat.S_IFDIR):
                raise UnsafeArchiveError(f"{archive}: {info.filename!r} is not a file or directory")
        corrupt = zf.testzip()
        if corrupt is not None:
            raise zipfile.BadZipFile(f"{archive}: corrupt member {corrupt}")
        zf.extractall(target)
        return len(infos)


def _extract_tar(source: BinaryIO, archive: Path, target: Path) -> int:
    with tarfile.open(fileobj=source) as tf:
        members = tf.getmembers()
        for member in members:
            if not (member.isreg() or member.isdir()):
                raise UnsafeArchiveError(f"{archive}: {member.name!r} is not a file or directory")
        _check_members(archive, [(m.name, m.isdir()) for m in members])
        # Types and paths are already vetted above; the "data" filter is a second check and
        # also strips setuid bits and ownership.
        tf.extractall(target, members=members, filter="data")
        return len(members)


def _extract_locked(archive: Path, dest: Path, expected_sha256: str | None) -> int:
    """The body of :func:`safe_extract`; the caller holds the lock of ``dest``."""
    with open(archive, "rb") as source:
        if dest.exists():
            raise FileExistsError(f"{dest} already exists; refusing to extract over it")
        actual = _sha256_of_handle(source)
        if expected_sha256 is not None and actual != expected_sha256:
            raise ValueError(
                f"{archive}: sha256 {actual} does not match recorded {expected_sha256}"
            )
        is_zip = zipfile.is_zipfile(source)
        source.seek(0)
        if not is_zip and not tarfile.is_tarfile(source):
            raise ValueError(f"{archive} is neither a zip nor a tar archive")
        source.seek(0)

        partial = dest.with_name(dest.name + ".partial")
        if partial.exists():
            # Left over from a run that was killed. Nobody else can be using it: the lock
            # is held.
            shutil.rmtree(partial)
        partial.mkdir()
        try:
            if is_zip:
                count = _extract_zip(source, archive, partial)
            else:
                count = _extract_tar(source, archive, partial)
            marker = Marker(MARKER_FORMAT, actual, take_inventory(partial))
            (partial / MARKER_NAME).write_text(json.dumps(asdict(marker)) + "\n", encoding="utf-8")
            partial.rename(dest)
        except BaseException:
            shutil.rmtree(partial, ignore_errors=True)
            raise
    return count


def safe_extract(archive: Path, dest: Path, expected_sha256: str | None = None) -> int:
    """Extract ``archive`` into the new directory ``dest``; return the number of members.

    Raises ``FileExistsError`` if ``dest`` exists, ``ValueError`` if ``expected_sha256`` is
    given and the archive has a different checksum, :class:`UnsafeArchiveError` for
    forbidden members, :class:`ExtractionInProgressError` if another process is extracting
    into ``dest``, and the library's own error for a corrupt archive. On any failure
    ``dest`` does not exist afterwards.
    """
    with _destination_lock(dest):
        return _extract_locked(archive, dest, expected_sha256)


@dataclass(frozen=True)
class ArchiveSpec:
    """One entry of ``data_sources.json``."""

    archive: str
    unpack_to: str
    sha256: str


def verified_marker(directory: Path) -> Marker:
    """Return the marker of an unpacked directory after checking the directory against it.

    For consumers that want to record which archive their input came from. The check
    compares paths, types and sizes, as :func:`unpack_one` does; a file rewritten in place
    with the same size is not noticed.
    """
    marker = read_marker(directory)
    if marker is None or marker.format != MARKER_FORMAT:
        raise StaleExtractionError(f"{directory} has no marker of the current format")
    if take_inventory(directory) != marker.inventory:
        raise StaleExtractionError(f"{directory} changed since it was unpacked")
    return marker


def unpack_one(spec: ArchiveSpec, root: Path) -> str:
    """Bring ``root/spec.unpack_to`` into existence from ``root/spec.archive``.

    Returns ``"unpacked"`` or ``"up to date"``. The archive checksum is verified on every
    call. An existing directory is reused only if its marker was written under the current
    rules, names that checksum, and still describes the directory: same paths, same types,
    same sizes. Otherwise :class:`StaleExtractionError` is raised and nothing is deleted,
    because removing a data directory should be a deliberate act.
    """
    archive = root / spec.archive
    dest = root / spec.unpack_to
    with _destination_lock(dest):
        if not dest.exists():
            _extract_locked(archive, dest, spec.sha256)
            return "unpacked"
        actual = sha256_of(archive)
        if actual != spec.sha256:
            raise ValueError(f"{archive}: sha256 {actual} does not match recorded {spec.sha256}")
        marker = read_marker(dest)
        if marker is None or marker.format != MARKER_FORMAT:
            raise StaleExtractionError(
                f"{dest} exists but has no marker of the current format, so its origin is "
                "unknown; remove the directory to unpack again"
            )
        if marker.source_sha256 != spec.sha256:
            raise StaleExtractionError(
                f"{dest} exists but was produced from archive {marker.source_sha256}, not "
                f"{spec.sha256}; remove the directory to unpack again"
            )
        found = take_inventory(dest)
        if found != marker.inventory:
            raise StaleExtractionError(
                f"{dest} changed since it was unpacked: now {found.files} files / "
                f"{found.bytes} bytes, marker says {marker.inventory.files} / "
                f"{marker.inventory.bytes}"
                + (
                    "; counts agree but names, types or individual sizes differ"
                    if (found.files, found.bytes)
                    == (marker.inventory.files, marker.inventory.bytes)
                    else ""
                )
                + "; remove the directory to unpack again"
            )
    return "up to date"
