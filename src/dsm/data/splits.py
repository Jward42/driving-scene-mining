"""Fixed data roles for the vision pipeline, and the lock on held-out labels.

Three roles, each mapped to one official BDD100K split:

- ``probe_train``: labeled pool for training linear probes. Never used to report results.
- ``dev``: everything that is *tuned* reads this role only: model choice, prompts,
  temperature, accept thresholds, and the choice of retrieval queries.
- ``test``: final numbers only.

What is protected is the *labels* of the test role, because a label is only useful for
judging or tuning a model. Image ids are not protected: embedding or labeling test images
without looking at their ground truth cannot leak anything.

Ground-truth tables are therefore stored one file per role, and
:func:`load_labels` refuses the test role unless the caller unlocks it and states a purpose;
each successful read is appended to an access log. The assignment follows the official
splits, so there is no random seed to lose; a committed manifest holds per-role counts and
checksums, and every load is verified against it.

The files of one build belong together. :func:`write_role_tables` publishes them with a
store manifest (``store.json``) that lists the SHA-256 of every file and is written last.
Readers accept a file only if it is the one the store manifest names, so a rebuild that
failed part-way, or one that is still running, is an error instead of a mixture of old and
new tables.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Literal, get_args

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from dsm.locking import exclusive_lock

#: role -> official BDD100K split
ROLE_TO_OFFICIAL: Mapping[str, str] = {"probe_train": "train", "dev": "val", "test": "test"}
ROLES: tuple[str, ...] = tuple(ROLE_TO_OFFICIAL)
#: Roles whose labels may be read freely.
OPEN_ROLES: tuple[str, ...] = ("probe_train", "dev")

LabelKind = Literal["image_labels", "objects"]
LABEL_KINDS: tuple[str, ...] = get_args(LabelKind)

SPLITS_SCHEMA = pa.schema(
    [
        pa.field("image_id", pa.string(), nullable=False),
        pa.field("role", pa.string(), nullable=False),
    ]
)

DEFAULT_ARTIFACT_DIR = Path("artifacts/bdd100k")
DEFAULT_MANIFEST_PATH = Path("splits/manifest.json")
DEFAULT_ACCESS_LOG = Path("splits/test_access_log.jsonl")
STORE_MANIFEST_NAME = "store.json"

#: Ids are hashed joined by newlines, so they must not contain whitespace themselves.
#: Used with ``fullmatch``: ``$`` alone would accept an id that ends in a newline.
_ID_PATTERN = re.compile(r"[A-Za-z0-9_.-]+")


class TestSetLockedError(RuntimeError):
    """Raised when test-role labels are requested without an explicit unlock."""

    __test__ = False  # not a pytest test class despite the name


class SplitMismatchError(ValueError):
    """Raised when roles on disk differ from the committed manifest."""


class StoreIntegrityError(RuntimeError):
    """Raised when a file of the ground-truth store is not the one its last build published."""


def _check_role(role: str) -> None:
    if role not in ROLES:
        raise ValueError(f"unknown role {role!r}; expected one of {ROLES}")


def splits_path(artifact_dir: Path = DEFAULT_ARTIFACT_DIR) -> Path:
    return artifact_dir / "splits.parquet"


def labels_path(kind: LabelKind, role: str, artifact_dir: Path = DEFAULT_ARTIFACT_DIR) -> Path:
    # Checked at run time, not only by the type checker: a kind such as "./image_labels"
    # would reach the same files while slipping past every kind-specific check.
    if kind not in LABEL_KINDS:
        raise ValueError(f"unknown label kind {kind!r}; expected one of {LABEL_KINDS}")
    _check_role(role)
    return artifact_dir / kind / f"{role}.parquet"


def assign_roles(image_labels: pa.Table) -> pa.Table:
    """Map every image to a role from its official split. Output is sorted by ``image_id``."""
    official_to_role = {official: role for role, official in ROLE_TO_OFFICIAL.items()}
    officials = image_labels["split_official"].to_pylist()
    unknown = sorted(set(officials) - set(official_to_role))
    if unknown:
        raise ValueError(f"official splits without a role: {unknown}")
    table = pa.table(
        {
            "image_id": image_labels["image_id"],
            "role": pa.array([official_to_role[o] for o in officials], pa.string()),
        },
        schema=SPLITS_SCHEMA,
    ).sort_by("image_id")
    _check_role_table(table)
    return table


def _check_role_table(table: pa.Table) -> None:
    """Reject tables the checksums below could not tell apart from a valid one."""
    ids = table["image_id"]
    roles = table["role"]
    if ids.null_count or roles.null_count:
        raise SplitMismatchError("null image_id or role")
    unknown = sorted(set(pc.unique(roles).to_pylist()) - set(ROLES))
    if unknown:
        raise SplitMismatchError(f"unknown roles: {unknown}")
    if pc.count_distinct(ids).as_py() != table.num_rows:
        raise SplitMismatchError("an image_id appears more than once")
    bad = [i for i in ids.to_pylist() if not _ID_PATTERN.fullmatch(i)]
    if bad:
        raise SplitMismatchError(f"malformed image ids, e.g. {bad[:3]}")


def _ids(table: pa.Table, role: str) -> list[str]:
    ids: list[str] = table.filter(pc.equal(table["role"], role))["image_id"].to_pylist()
    return sorted(ids)


def checksum(ids: list[str]) -> str:
    """SHA-256 over the sorted ids joined by newlines: identical sets give identical sums."""
    return hashlib.sha256("\n".join(sorted(ids)).encode("utf-8")).hexdigest()


def build_manifest(table: pa.Table) -> dict[str, dict[str, object]]:
    _check_role_table(table)
    manifest: dict[str, dict[str, object]] = {}
    for role in ROLES:
        ids = _ids(table, role)
        manifest[role] = {
            "official_split": ROLE_TO_OFFICIAL[role],
            "count": len(ids),
            "sha256": checksum(ids),
        }
    return manifest


def read_manifest(manifest_path: Path = DEFAULT_MANIFEST_PATH) -> dict[str, dict[str, object]]:
    manifest: dict[str, dict[str, object]] = json.loads(manifest_path.read_text(encoding="utf-8"))
    return manifest


def verify_manifest(table: pa.Table, manifest_path: Path = DEFAULT_MANIFEST_PATH) -> None:
    """Raise if the full role table differs in any way from the committed manifest."""
    expected = read_manifest(manifest_path)
    actual = build_manifest(table)  # also rejects unknown roles, nulls, duplicates
    if actual != expected:
        raise SplitMismatchError(
            f"splits differ from {manifest_path}: expected {expected}, got {actual}"
        )


def _read_published(path: Path, artifact_dir: Path, columns: list[str] | None = None) -> pa.Table:
    """Read one file of the store, but only if it is the file the store manifest names.

    The bytes are read once, hashed, and parsed from memory, so what was verified is what
    is returned even if a rebuild replaces the file in the meantime.
    """
    manifest_path = artifact_dir / STORE_MANIFEST_NAME
    if not manifest_path.is_file():
        raise StoreIntegrityError(
            f"{manifest_path} is missing: the store was never completely built, or a rebuild "
            "is running or has failed; rebuild it"
        )
    published = json.loads(manifest_path.read_text(encoding="utf-8"))["files"]
    data = path.read_bytes()
    key = path.relative_to(artifact_dir).as_posix()
    if published.get(key) != hashlib.sha256(data).hexdigest():
        raise StoreIntegrityError(
            f"{path} is not the file published by the last complete build; rebuild the store"
        )
    return pq.read_table(pa.BufferReader(data), columns=columns)


def _verify_role_ids(ids: list[str], role: str, manifest_path: Path) -> None:
    bad = [i for i in ids if not _ID_PATTERN.fullmatch(i)]
    if bad:
        raise SplitMismatchError(f"malformed image ids, e.g. {bad[:3]}")
    expected = read_manifest(manifest_path)[role]
    if len(ids) != expected["count"] or checksum(ids) != expected["sha256"]:
        raise SplitMismatchError(
            f"ids of role {role!r} do not match {manifest_path} "
            f"(got {len(ids)} ids, expected {expected['count']})"
        )


def load_ids(
    role: str,
    *,
    artifact_dir: Path = DEFAULT_ARTIFACT_DIR,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
) -> list[str]:
    """Return the sorted image ids of one role, verified against the manifest.

    Ids are not secret (see the module docstring), so no role is locked here.
    """
    _check_role(role)
    table = _read_published(splits_path(artifact_dir), artifact_dir)
    ids = _ids(table, role)
    _verify_role_ids(ids, role, manifest_path)
    return ids


def _box_counts(objects: pa.Table) -> dict[str, int]:
    counts = pc.value_counts(objects["image_id"])
    return dict(
        zip(counts.field("values").to_pylist(), counts.field("counts").to_pylist(), strict=True)
    )


def load_labels(
    kind: LabelKind,
    role: str,
    *,
    artifact_dir: Path = DEFAULT_ARTIFACT_DIR,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    unlock_test: bool = False,
    purpose: str | None = None,
    access_log: Path = DEFAULT_ACCESS_LOG,
) -> pa.Table:
    """Return the ground-truth table of one role.

    The test role needs ``unlock_test=True`` (the literal boolean) and a non-blank
    ``purpose``. Before anything is returned the table is checked: the image table must hold
    exactly the ids the manifest pins for the role, and the box table must hold exactly as
    many boxes per image as the image table of the same role declares. Every file involved
    must be the one published by the last complete build (see the module docstring).

    A test-role read that passed those checks is appended to ``access_log``. One entry means
    "a verified table was about to be handed to the caller". It is a record kept by
    cooperating code, not a security boundary: reading the Parquet file directly bypasses
    it, and a process killed between the read and the append leaves no entry.
    """
    path = labels_path(kind, role, artifact_dir)  # validates kind and role
    if role not in OPEN_ROLES:
        if unlock_test is not True or not isinstance(purpose, str) or not purpose.strip():
            raise TestSetLockedError(
                "test labels are for final numbers only; pass unlock_test=True and a purpose"
            )
    table = _read_published(path, artifact_dir)
    expected_ids = set(load_ids(role, artifact_dir=artifact_dir, manifest_path=manifest_path))
    if kind == "image_labels":
        images = table
    else:
        images = _read_published(
            labels_path("image_labels", role, artifact_dir),
            artifact_dir,
            columns=["image_id", "n_boxes"],
        )
    image_ids = images["image_id"].to_pylist()
    if set(image_ids) != expected_ids or len(image_ids) != len(expected_ids):
        raise SplitMismatchError(f"image_labels of role {role!r} do not cover exactly its ids")
    if kind == "objects":
        declared = {
            i: n for i, n in zip(image_ids, images["n_boxes"].to_pylist(), strict=True) if n
        }
        if _box_counts(table) != declared:
            raise SplitMismatchError(
                f"objects of role {role!r} do not match the box counts of its image labels"
            )
    if role not in OPEN_ROLES:
        assert purpose is not None
        access_log.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
            "kind": kind,
            "purpose": purpose.strip(),
        }
        with open(access_log, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return table


def _publish(planned: list[tuple[Path, pa.Table]], artifact_dir: Path) -> None:
    """Write ``planned`` so that readers see either the previous build, the new one, or an error.

    1. Every table is written under a temporary name and hashed.
    2. The store manifest is removed. From here on readers refuse the store.
    3. The temporary files are renamed onto the final names.
    4. The new store manifest is written under a temporary name and renamed into place.

    A failure in step 1 leaves the previous build intact. A failure in step 3 or 4 leaves a
    store without a manifest, which readers refuse; it never leaves a readable mixture.
    """
    manifest_path = artifact_dir / STORE_MANIFEST_NAME
    temporaries: list[Path] = []
    try:
        staged: list[tuple[Path, Path]] = []
        published: dict[str, str] = {}
        for path, table in planned:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".tmp")
            temporaries.append(tmp)  # registered first: a failed write must not leave it
            pq.write_table(table, tmp, compression="zstd")
            published[path.relative_to(artifact_dir).as_posix()] = hashlib.sha256(
                tmp.read_bytes()
            ).hexdigest()
            staged.append((tmp, path))
        manifest_tmp = manifest_path.with_name(manifest_path.name + ".tmp")
        temporaries.append(manifest_tmp)
        manifest_tmp.write_text(
            json.dumps({"files": dict(sorted(published.items()))}, indent=2) + "\n",
            encoding="utf-8",
        )
        manifest_path.unlink(missing_ok=True)
        for tmp, path in staged:
            os.replace(tmp, path)
        os.replace(manifest_tmp, manifest_path)
    finally:
        for tmp in temporaries:
            tmp.unlink(missing_ok=True)


def write_role_tables(
    image_labels: pa.Table,
    objects: pa.Table,
    roles: pa.Table,
    artifact_dir: Path = DEFAULT_ARTIFACT_DIR,
) -> None:
    """Write the role table, one ground-truth file per role and kind, and the store manifest.

    Nothing is written until every row has a role. One writer at a time per store, enforced
    with a file lock. See :func:`_publish` for what a failure leaves behind.
    """
    role_of = dict(zip(roles["image_id"].to_pylist(), roles["role"].to_pylist(), strict=True))
    tables: dict[LabelKind, pa.Table] = {"image_labels": image_labels, "objects": objects}
    planned: list[tuple[Path, pa.Table]] = [(splits_path(artifact_dir), roles)]
    for kind, table in tables.items():
        unknown = sorted(set(table["image_id"].to_pylist()) - role_of.keys())
        if unknown:
            raise SplitMismatchError(f"{kind} rows without a role, e.g. {unknown[:3]}")
        row_roles = pa.array([role_of[i] for i in table["image_id"].to_pylist()], pa.string())
        for role in ROLES:
            planned.append(
                (labels_path(kind, role, artifact_dir), table.filter(pc.equal(row_roles, role)))
            )
    with exclusive_lock(artifact_dir.with_name(artifact_dir.name + ".lock")):
        _publish(planned, artifact_dir)
