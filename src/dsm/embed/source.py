"""Describe where the images of an extraction came from, as part of a store's identity."""

from __future__ import annotations

from pathlib import Path

from dsm.data import archives


class ImageSourceError(ValueError):
    """The image directory is not covered by the extraction marker that would describe it."""


def describe_source(images_dir: Path, unpacked_root: Path) -> dict[str, str]:
    """Return the identity fields for images read from ``images_dir``.

    ``unpacked_root`` is the directory an archive was unpacked into; its extraction marker
    names the archive and inventories the tree. ``images_dir`` has to lie inside it:
    otherwise the store would name one archive and hold the pixels of some other tree. The
    directory is checked against the marker before anything is returned.
    """
    try:
        subdir = images_dir.resolve().relative_to(unpacked_root.resolve())
    except ValueError as exc:
        raise ImageSourceError(
            f"{images_dir} is not inside {unpacked_root}, whose marker would describe it"
        ) from exc
    marker = archives.verified_marker(unpacked_root)
    return {
        "images_archive_sha256": marker.source_sha256,
        "images_tree_sha256": marker.inventory.tree_sha256,
        "images_subdir": subdir.as_posix(),
    }
