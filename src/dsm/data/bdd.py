"""Read BDD100K per-image label files into flat tables.

The label package ships one JSON file per image. Each file carries three image-level
attributes (weather, scene, timeofday) and a list of objects; objects with a ``box2d`` are
countable things (cars, people, ...), objects with a ``poly2d`` are lane and drivable-area
geometry that this project does not use.

These labels are ground truth for *evaluation only*. Nothing in the labeling pipeline reads
them.
"""

from __future__ import annotations

import json
import multiprocessing
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import pyarrow as pa

from dsm.schemas import (
    BDD_BOX_CATEGORIES,
    BDD_IMAGE_LABELS,
    BDD_OBJECTS,
    box_count_column,
    conform,
)

OFFICIAL_SPLITS: tuple[str, ...] = ("train", "val", "test")
#: Splits whose labels may be read freely. The third one is held out for final evaluation.
OPEN_OFFICIAL_SPLITS: tuple[str, ...] = ("train", "val")
ATTRIBUTES: tuple[str, ...] = ("weather", "scene", "timeofday")
#: Categories that are geometry (poly2d), not countable boxes.
POLYGON_CATEGORY_PREFIXES: tuple[str, ...] = ("lane/", "area/")

ImageRow = dict[str, Any]
ObjectRow = dict[str, Any]


def _flag(attrs: dict[str, Any], key: str, image_id: str) -> bool:
    value = attrs.get(key)
    if not isinstance(value, bool):
        raise ValueError(f"{image_id}: box attribute {key!r} must be a boolean, got {value!r}")
    return value


def parse_label(doc: dict[str, Any], split: str) -> tuple[ImageRow, list[ObjectRow]]:
    """Turn one decoded label file into one image row and its box rows.

    Raises ``ValueError`` on anything that does not match the format seen in the data:
    not exactly one frame, a box category outside the known list, an object that has
    neither a box nor (for lane and drivable-area categories) a non-empty polygon, or an
    occlusion/truncation flag that is not a boolean. A format change is then noticed instead
    of silently producing wrong counts.
    """
    image_id = doc["name"]
    frames = doc["frames"]
    if len(frames) != 1:
        raise ValueError(f"{image_id}: expected exactly 1 frame, got {len(frames)}")
    attrs = doc["attributes"]
    row: ImageRow = {"image_id": image_id, "split_official": split}
    for key in ATTRIBUTES:
        row[key] = attrs[key]
    counts = dict.fromkeys(BDD_BOX_CATEGORIES, 0)
    objects: list[ObjectRow] = []
    for obj in frames[0]["objects"]:
        category = obj["category"]
        box = obj.get("box2d")
        if box is None:
            if not category.startswith(POLYGON_CATEGORY_PREFIXES):
                raise ValueError(f"{image_id}: {category!r} object has no box2d")
            polygon = obj.get("poly2d")
            if not isinstance(polygon, list) or not polygon:
                raise ValueError(f"{image_id}: {category!r} object has neither box2d nor poly2d")
            continue  # lane / drivable-area polygon, not used by this project
        if category not in counts:
            raise ValueError(f"{image_id}: unknown box category {category!r}")
        counts[category] += 1
        obj_attrs = obj.get("attributes") or {}
        objects.append(
            {
                "image_id": image_id,
                "split_official": split,
                "category": category,
                "x1": box["x1"],
                "y1": box["y1"],
                "x2": box["x2"],
                "y2": box["y2"],
                "occluded": _flag(obj_attrs, "occluded", image_id),
                "truncated": _flag(obj_attrs, "truncated", image_id),
            }
        )
    row["n_boxes"] = len(objects)
    for category, n in counts.items():
        row[box_count_column(category)] = n
    return row, objects


def _parse_files(args: tuple[str, Sequence[str]]) -> tuple[list[ImageRow], list[ObjectRow]]:
    split, paths = args
    images: list[ImageRow] = []
    objects: list[ObjectRow] = []
    for path in paths:
        with open(path, encoding="utf-8") as fh:
            row, objs = parse_label(json.load(fh), split)
        images.append(row)
        objects.extend(objs)
    return images, objects


def _chunks(items: Sequence[str], size: int) -> Iterable[Sequence[str]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def build_label_tables(
    labels_root: Path,
    splits: Sequence[str] = OPEN_OFFICIAL_SPLITS,
    workers: int = 8,
    chunk_size: int = 500,
) -> tuple[pa.Table, pa.Table]:
    """Parse the label files of open splits under ``labels_root/<split>/`` into two tables.

    Returns ``(image_labels, objects)`` conforming to :data:`dsm.schemas.BDD_IMAGE_LABELS`
    and :data:`dsm.schemas.BDD_OBJECTS`, both sorted by ``image_id`` so that the output is
    identical from run to run regardless of how the work was split across processes.

    The held-out split is refused here. Its labels are read through
    :func:`dsm.data.splits.load_labels`, which asks for an unlock and logs the read.
    """
    held_out = sorted(set(splits) - set(OPEN_OFFICIAL_SPLITS))
    if held_out:
        raise ValueError(
            f"splits {held_out} are not open; held-out labels are read through "
            "dsm.data.splits.load_labels"
        )
    return _build(labels_root, splits, workers, chunk_size)


def build_store_tables(
    labels_root: Path, workers: int = 8, chunk_size: int = 500
) -> tuple[pa.Table, pa.Table]:
    """Parse all three official splits, held-out labels included.

    For the one command that builds the ground-truth store (``scripts/build_bdd_tables.py``)
    and nothing else: the tables it returns are meant to be written straight into the
    per-role files, not inspected.
    """
    return _build(labels_root, OFFICIAL_SPLITS, workers, chunk_size)


def _build(
    labels_root: Path, splits: Sequence[str], workers: int, chunk_size: int
) -> tuple[pa.Table, pa.Table]:
    jobs: list[tuple[str, Sequence[str]]] = []
    for split in splits:
        files = sorted(str(p) for p in (labels_root / split).glob("*.json"))
        if not files:
            raise FileNotFoundError(f"no label files under {labels_root / split}")
        jobs.extend((split, chunk) for chunk in _chunks(files, chunk_size))

    images: list[ImageRow] = []
    objects: list[ObjectRow] = []
    # "spawn" rather than the default fork: the parent may already hold threads (Arrow,
    # BLAS), and forking a multi-threaded process can deadlock the children.
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
        for img_rows, obj_rows in pool.map(_parse_files, jobs):
            images.extend(img_rows)
            objects.extend(obj_rows)

    # Passing the schema keeps the columns even when a list is empty (for example a set of
    # images that carry only lane polygons and no boxes).
    image_table = conform(
        pa.Table.from_pylist(images, schema=BDD_IMAGE_LABELS), BDD_IMAGE_LABELS
    ).sort_by("image_id")
    object_table = conform(pa.Table.from_pylist(objects, schema=BDD_OBJECTS), BDD_OBJECTS).sort_by(
        [
            ("image_id", "ascending"),
            ("category", "ascending"),
            ("x1", "ascending"),
            ("y1", "ascending"),
            ("x2", "ascending"),
            ("y2", "ascending"),
        ]
    )
    ids = image_table["image_id"]
    if len(ids.unique()) != len(ids):
        raise ValueError("duplicate image_id across label files")
    return image_table, object_table
