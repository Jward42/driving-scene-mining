"""A sharded, resumable, verifiable store of image embeddings.

Layout of one store directory::

    store.json                   what the store is for: model, dimension, ids, shard size, ...
    shard-00000.parquet          image_id + embedding, shard_size rows, ids in sorted order
    shard-00000.record.json      written right after its shard: the shard's SHA-256, its
                                 index, and the SHA-256 of the store.json it belongs to
    shard-00001.parquet
    ...
    complete.json                written last: the SHA-256 of store.json and of every shard

Design points:

- The shard an image belongs to is a pure function of the sorted id list and the shard
  size, so an interrupted run can tell exactly which shards remain.
- A shard is written under a temporary name and renamed, so a shard file either holds all
  its rows or does not exist. A record is written next to it at that moment, and a shard
  counts as done only while it matches its record and the record names this store's
  ``store.json`` and this shard index. A shard that was damaged, replaced, or copied in
  from a store with another identity (with or without its record) is therefore recomputed
  on the next run, never adopted; so is every shard if ``store.json`` itself is replaced.
- ``store.json`` is written before the first shard and must match on every later run, so a
  run with a different model, id list, precision or library version cannot continue
  someone else's store.
- Readers require ``complete.json`` and check ``store.json`` and each shard against it: a
  store that is still being filled, or was changed afterwards, does not load.
- Writers must hold :func:`writer_lock`, so two runs cannot fill one directory at once.

This module needs neither torch nor a GPU: everything downstream of extraction (labeling,
calibration, retrieval) reads the store on a CPU.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from dsm.locking import exclusive_lock
from dsm.schemas import embeddings_schema

STORE_META_NAME = "store.json"
COMPLETE_NAME = "complete.json"
#: Largest accepted deviation of an embedding's L2 norm from 1. Rows normalised in float32
#: are off by about 2e-7, rows normalised in float16 by up to about 3e-4 (measured on
#: 10,000 random 768-dimensional vectors), so this bound passes the first and rejects the
#: second with a wide margin on both sides.
NORM_TOLERANCE = 1e-5


class StoreMismatchError(ValueError):
    """An existing store was created for something else than what is being written."""


class StoreIncompleteError(RuntimeError):
    """The store is missing its completion record or a shard differs from it."""


def ids_digest(ids: Sequence[str]) -> str:
    """SHA-256 of the ids in the given order, joined by newlines."""
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()


def plan_shards(ids: Sequence[str], shard_size: int) -> list[list[str]]:
    """Split the sorted ids into consecutive shards of ``shard_size`` (the last may be short)."""
    if shard_size <= 0:
        raise ValueError("shard_size must be positive")
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate image ids")
    ordered = sorted(ids)
    return [ordered[i : i + shard_size] for i in range(0, len(ordered), shard_size)]


def shard_path(store_dir: Path, index: int) -> Path:
    return store_dir / f"shard-{index:05d}.parquet"


def record_path(store_dir: Path, index: int) -> Path:
    return store_dir / f"shard-{index:05d}.record.json"


def store_digest(store_dir: Path) -> str:
    """SHA-256 of ``store.json`` as it is on disk: the store's identity in one value."""
    return _sha256_file(store_dir / STORE_META_NAME)


@contextmanager
def writer_lock(store_dir: Path) -> Iterator[None]:
    """Hold the store's writer lock; raises ``LockHeldError`` if another run has it.

    The lock file sits next to the store directory, not inside it, so it is not part of
    what gets hashed, copied or cached as the store.
    """
    with exclusive_lock(store_dir.with_name(store_dir.name + ".lock")):
        yield


def _write_text_atomically(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def store_meta(
    model_id: str,
    dim: int,
    ids: Sequence[str],
    shard_size: int,
    produced_with: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """The content of ``store.json``: everything that determines what the shards must hold.

    ``produced_with`` names whatever else changes the numbers without changing the model:
    numeric precision and the versions of the libraries that do the work. A run under a
    different library version may not add shards to an existing store, because the result
    would be a store whose rows are not comparable with each other.
    """
    ordered = sorted(ids)
    return {
        "model_id": model_id,
        "dim": dim,
        "n_images": len(ordered),
        "ids_sha256": ids_digest(ordered),
        "shard_size": shard_size,
        "n_shards": len(plan_shards(ordered, shard_size)),
        "produced_with": dict(sorted((produced_with or {}).items())),
    }


def init_store(store_dir: Path, meta: Mapping[str, Any]) -> None:
    """Create the store, or check that an existing one was created for the same thing."""
    store_dir.mkdir(parents=True, exist_ok=True)
    path = store_dir / STORE_META_NAME
    if not path.is_file():
        orphans = sorted(p.name for p in store_dir.glob("shard-*")) + [
            name for name in (COMPLETE_NAME,) if (store_dir / name).exists()
        ]
        if orphans:
            # Shards without the file that says what they are could be anything; giving
            # them this run's identity would relabel them.
            raise StoreMismatchError(
                f"{store_dir} has no {STORE_META_NAME} but holds {orphans[0]} and "
                f"{len(orphans) - 1} more files; remove the directory or use another one"
            )
    if path.is_file():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing != dict(meta):
            differing = sorted(
                k for k in set(existing) | set(meta) if existing.get(k) != meta.get(k)
            )
            raise StoreMismatchError(
                f"{store_dir} was created with different settings ({', '.join(differing)}); "
                "use another directory or remove this one"
            )
        return
    _write_text_atomically(path, json.dumps(dict(meta), indent=2) + "\n")


def read_meta(store_dir: Path) -> dict[str, Any]:
    meta: dict[str, Any] = json.loads((store_dir / STORE_META_NAME).read_text(encoding="utf-8"))
    return meta


def write_shard(store_dir: Path, index: int, ids: Sequence[str], embeddings: np.ndarray) -> None:
    """Validate one shard and write it atomically."""
    dim = int(read_meta(store_dir)["dim"])
    if embeddings.dtype != np.float32:
        raise TypeError(f"embeddings must be float32, got {embeddings.dtype}")
    if embeddings.shape != (len(ids), dim):
        raise ValueError(f"expected shape {(len(ids), dim)}, got {embeddings.shape}")
    if not np.isfinite(embeddings).all():
        raise ValueError(f"shard {index}: embeddings contain NaN or infinity")
    norms = np.linalg.norm(embeddings.astype(np.float64), axis=1)
    worst = float(np.abs(norms - 1.0).max()) if len(ids) else 0.0
    if worst > NORM_TOLERANCE:
        raise ValueError(f"shard {index}: an embedding has L2 norm off by {worst:.2e} from 1")
    table = pa.table(
        {
            "image_id": pa.array(list(ids), pa.string()),
            "embedding": pa.FixedSizeListArray.from_arrays(
                pa.array(embeddings.reshape(-1), pa.float32()), dim
            ),
        },
        schema=embeddings_schema(dim),
    )
    path = shard_path(store_dir, index)
    record = record_path(store_dir, index)
    tmp = path.with_name(path.name + ".tmp")
    try:
        pq.write_table(table, tmp, compression="zstd")
        content = {
            "index": index,
            "shard_sha256": _sha256_file(tmp),
            "store_sha256": store_digest(store_dir),
        }
        # The old record goes first and the new one comes last: at every point in between
        # the shard has no valid record and counts as not done.
        record.unlink(missing_ok=True)
        os.replace(tmp, path)
        _write_text_atomically(record, json.dumps(content) + "\n")
    finally:
        tmp.unlink(missing_ok=True)


def recorded_checksum(store_dir: Path, index: int) -> str | None:
    """The checksum recorded when this store wrote this shard, or None.

    None also when the record was written for another shard index or under another
    ``store.json``: such a record says nothing about what this store should hold.
    """
    try:
        record = json.loads(record_path(store_dir, index).read_text(encoding="utf-8"))
        if record["index"] != index or record["store_sha256"] != store_digest(store_dir):
            return None
        return str(record["shard_sha256"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def shard_is_done(store_dir: Path, index: int, ids: Sequence[str]) -> bool:
    """True if the shard still is the file this store wrote and holds exactly ``ids``."""
    path = shard_path(store_dir, index)
    if not path.is_file():
        return False
    data = path.read_bytes()
    if recorded_checksum(store_dir, index) != hashlib.sha256(data).hexdigest():
        return False
    try:
        stored = pq.read_table(pa.BufferReader(data), columns=["image_id"])
    except (OSError, pa.ArrowException):
        return False
    return bool(stored["image_id"].to_pylist() == list(ids))


def pending_shards(store_dir: Path, ids: Sequence[str]) -> list[int]:
    """Indices of the shards that still have to be computed."""
    shard_size = int(read_meta(store_dir)["shard_size"])
    return [
        index
        for index, shard_ids in enumerate(plan_shards(ids, shard_size))
        if not shard_is_done(store_dir, index, shard_ids)
    ]


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def finalize(store_dir: Path) -> None:
    """Write ``complete.json`` after checking that every planned shard is present."""
    meta = read_meta(store_dir)
    n_shards = int(meta["n_shards"])
    missing = [i for i in range(n_shards) if not shard_path(store_dir, i).is_file()]
    if missing:
        raise StoreIncompleteError(f"{store_dir}: shards {missing[:5]} are missing")
    shards: dict[str, str] = {}
    for i in range(n_shards):
        digest = _sha256_file(shard_path(store_dir, i))
        if recorded_checksum(store_dir, i) != digest:
            raise StoreIncompleteError(
                f"{shard_path(store_dir, i)} is not the file this store wrote; run the "
                "extraction again to recompute it"
            )
        shards[shard_path(store_dir, i).name] = digest
    record = {"store_sha256": store_digest(store_dir), "shards": shards}
    _write_text_atomically(store_dir / COMPLETE_NAME, json.dumps(record, indent=2) + "\n")


def is_complete(store_dir: Path) -> bool:
    return (store_dir / COMPLETE_NAME).is_file()


def load(
    store_dir: Path, ids: Sequence[str] | None = None, *, model_id: str | None = None
) -> tuple[list[str], np.ndarray]:
    """Return ``(ids, matrix)`` with one float32 row per id.

    Without ``ids`` the whole store is returned in sorted id order. With ``ids`` the rows
    follow the given order; an id the store does not hold is an error. Every shard is
    checked against ``complete.json`` before it is used.

    A reader that was handed a path built from a configuration passes ``model_id``: the
    path says what was asked for, the store says what is in it, and a store of another
    encoder or resize mode has the same ids and the same width. The check is made on the
    same bytes of ``store.json`` that the shards are verified against.
    """
    complete_path = store_dir / COMPLETE_NAME
    if not complete_path.is_file():
        raise StoreIncompleteError(f"{store_dir} has no {COMPLETE_NAME}; extraction did not finish")
    complete = json.loads(complete_path.read_text(encoding="utf-8"))
    meta_bytes = (store_dir / STORE_META_NAME).read_bytes()
    if complete.get("store_sha256") != hashlib.sha256(meta_bytes).hexdigest():
        raise StoreIncompleteError(
            f"{store_dir / STORE_META_NAME} is not the one this store was completed with"
        )
    meta = json.loads(meta_bytes)
    if model_id is not None and meta["model_id"] != model_id:
        raise StoreMismatchError(
            f"{store_dir} holds embeddings of {meta['model_id']}, not of {model_id}"
        )
    expected = complete["shards"]
    dim = int(meta["dim"])
    all_ids: list[str] = []
    blocks: list[np.ndarray] = []
    for index in range(int(meta["n_shards"])):
        path = shard_path(store_dir, index)
        data = path.read_bytes()
        if expected.get(path.name) != hashlib.sha256(data).hexdigest():
            raise StoreIncompleteError(f"{path} differs from the completion record")
        table = pq.read_table(pa.BufferReader(data))
        all_ids.extend(table["image_id"].to_pylist())
        flat = table["embedding"].combine_chunks().flatten().to_numpy(zero_copy_only=False)
        blocks.append(flat.astype(np.float32, copy=False).reshape(-1, dim))
    matrix = np.concatenate(blocks) if blocks else np.zeros((0, dim), np.float32)
    if ids_digest(all_ids) != meta["ids_sha256"]:
        raise StoreIncompleteError(f"{store_dir}: stored ids differ from {STORE_META_NAME}")
    if ids is None:
        return all_ids, matrix
    row_of = {image_id: row for row, image_id in enumerate(all_ids)}
    missing = [i for i in ids if i not in row_of]
    if missing:
        raise KeyError(f"{len(missing)} ids are not in {store_dir}, e.g. {missing[:3]}")
    return list(ids), matrix[[row_of[i] for i in ids]]
