import json
from pathlib import Path

import numpy as np
import pytest

from dsm.embed import store
from dsm.locking import LockHeldError

DIM = 4


def unit_rows(n: int, seed: int = 0) -> np.ndarray:
    rows = np.random.default_rng(seed).normal(size=(n, DIM))
    return (rows / np.linalg.norm(rows, axis=1, keepdims=True)).astype(np.float32)


def fill(store_dir: Path, ids: list[str], shard_size: int = 3) -> np.ndarray:
    """Create a complete store for ``ids``; return the matrix in sorted-id order."""
    store.init_store(store_dir, store.store_meta("fake:model", DIM, ids, shard_size))
    matrix = unit_rows(len(ids))
    start = 0
    for index, shard_ids in enumerate(store.plan_shards(ids, shard_size)):
        store.write_shard(store_dir, index, shard_ids, matrix[start : start + len(shard_ids)])
        start += len(shard_ids)
    store.finalize(store_dir)
    return matrix


IDS = [f"img-{i:02d}" for i in (5, 3, 1, 4, 2, 0, 6)]


def test_shard_plan_is_a_function_of_the_sorted_ids() -> None:
    assert store.plan_shards(IDS, 3) == [
        ["img-00", "img-01", "img-02"],
        ["img-03", "img-04", "img-05"],
        ["img-06"],
    ]
    assert store.plan_shards(IDS[::-1], 3) == store.plan_shards(IDS, 3)
    assert store.plan_shards([], 3) == []
    with pytest.raises(ValueError, match="duplicate"):
        store.plan_shards(["a", "a"], 3)
    with pytest.raises(ValueError, match="positive"):
        store.plan_shards(["a"], 0)


def test_round_trip_in_sorted_and_requested_order(tmp_path: Path) -> None:
    matrix = fill(tmp_path, IDS)
    ids, loaded = store.load(tmp_path)
    assert ids == sorted(IDS)
    np.testing.assert_array_equal(loaded, matrix)
    assert loaded.dtype == np.float32

    wanted = ["img-06", "img-00", "img-03"]
    ids, subset = store.load(tmp_path, wanted)
    assert ids == wanted
    np.testing.assert_array_equal(subset, matrix[[6, 0, 3]])
    with pytest.raises(KeyError, match="not in"):
        store.load(tmp_path, ["img-99"])


def test_store_without_completion_record_does_not_load(tmp_path: Path) -> None:
    fill(tmp_path, IDS)
    (tmp_path / store.COMPLETE_NAME).unlink()
    assert not store.is_complete(tmp_path)
    with pytest.raises(store.StoreIncompleteError, match="did not finish"):
        store.load(tmp_path)


def test_shard_changed_after_completion_does_not_load(tmp_path: Path) -> None:
    fill(tmp_path, IDS)
    ids = store.plan_shards(IDS, 3)[1]
    store.write_shard(tmp_path, 1, ids, unit_rows(3, seed=9))  # same ids, other vectors
    with pytest.raises(store.StoreIncompleteError, match="differs from the completion record"):
        store.load(tmp_path)


def test_finalize_refuses_a_store_with_missing_shards(tmp_path: Path) -> None:
    store.init_store(tmp_path, store.store_meta("fake:model", DIM, IDS, 3))
    store.write_shard(tmp_path, 0, store.plan_shards(IDS, 3)[0], unit_rows(3))
    with pytest.raises(store.StoreIncompleteError, match="missing"):
        store.finalize(tmp_path)
    assert store.pending_shards(tmp_path, IDS) == [1, 2]


@pytest.mark.parametrize(
    ("change", "field"),
    [
        ({"model_id": "other:model"}, "model_id"),
        ({"dim": DIM + 1}, "dim"),
        ({"ids": [*IDS, "img-99"]}, "ids_sha256"),
        ({"shard_size": 2}, "shard_size"),
        ({"produced_with": {"precision": "fp32"}}, "produced_with"),
        ({"produced_with": {"torch": "9.9"}}, "produced_with"),
    ],
)
def test_existing_store_cannot_be_continued_with_other_settings(
    tmp_path: Path, change: dict, field: str
) -> None:
    fill(tmp_path, IDS)
    args = {"model_id": "fake:model", "dim": DIM, "ids": IDS, "shard_size": 3} | change
    with pytest.raises(store.StoreMismatchError, match=field):
        store.init_store(tmp_path, store.store_meta(**args))
    store.init_store(tmp_path, store.store_meta("fake:model", DIM, IDS, 3))  # same: accepted


@pytest.mark.parametrize(
    ("make", "error", "message"),
    [
        (lambda: unit_rows(3).astype(np.float64), TypeError, "float32"),
        (lambda: unit_rows(2), ValueError, "expected shape"),
        (lambda: unit_rows(3) * 1.01, ValueError, "L2 norm"),
        (lambda: np.full((3, DIM), np.nan, np.float32), ValueError, "NaN"),
    ],
)
def test_write_shard_rejects_bad_embeddings(
    tmp_path: Path, make: object, error: type[Exception], message: str
) -> None:
    store.init_store(tmp_path, store.store_meta("fake:model", DIM, IDS, 3))
    with pytest.raises(error, match=message):
        store.write_shard(tmp_path, 0, store.plan_shards(IDS, 3)[0], make())  # type: ignore[operator]
    assert not store.shard_path(tmp_path, 0).exists()
    assert not list(tmp_path.glob("*.tmp"))


def test_shard_with_other_ids_or_garbage_counts_as_not_done(tmp_path: Path) -> None:
    fill(tmp_path, IDS)
    shards = store.plan_shards(IDS, 3)
    assert store.shard_is_done(tmp_path, 0, shards[0])
    assert not store.shard_is_done(tmp_path, 0, shards[1])
    store.shard_path(tmp_path, 0).write_bytes(b"not parquet")
    assert not store.shard_is_done(tmp_path, 0, shards[0])
    assert store.pending_shards(tmp_path, IDS) == [0]


def test_store_meta_records_the_plan(tmp_path: Path) -> None:
    fill(tmp_path, IDS)
    meta = json.loads((tmp_path / store.STORE_META_NAME).read_text())
    assert meta == {
        "produced_with": {},
        "model_id": "fake:model",
        "dim": DIM,
        "n_images": 7,
        "ids_sha256": store.ids_digest(sorted(IDS)),
        "shard_size": 3,
        "n_shards": 3,
    }


def test_replaced_shard_is_recomputed_not_adopted(tmp_path: Path) -> None:
    fill(tmp_path, IDS)
    shards = store.plan_shards(IDS, 3)
    original = store.shard_path(tmp_path, 1).read_bytes()

    # A valid shard with the right ids but other rows, as if copied from another model's
    # store. Written through a second store so that the file itself is well-formed.
    other = tmp_path / "other"
    store.init_store(other, store.store_meta("fake:other", DIM, IDS, 3))
    store.write_shard(other, 1, shards[1], unit_rows(3, seed=9))
    store.shard_path(tmp_path, 1).write_bytes(store.shard_path(other, 1).read_bytes())

    with pytest.raises(store.StoreIncompleteError, match="differs from the completion record"):
        store.load(tmp_path)
    # The ids match, but the file is not the one this store wrote: it is pending again,
    # and finalizing must not issue a new completion record for it.
    assert store.pending_shards(tmp_path, IDS) == [1]
    with pytest.raises(store.StoreIncompleteError, match="not the file this store wrote"):
        store.finalize(tmp_path)

    store.write_shard(tmp_path, 1, shards[1], unit_rows(len(IDS))[3:6])
    store.finalize(tmp_path)
    assert store.shard_path(tmp_path, 1).read_bytes() == original
    store.load(tmp_path)


def test_shard_without_its_record_counts_as_not_done(tmp_path: Path) -> None:
    fill(tmp_path, IDS)
    store.record_path(tmp_path, 0).unlink()
    assert store.pending_shards(tmp_path, IDS) == [0]


def test_shard_copied_in_with_its_record_from_another_store_is_not_adopted(
    tmp_path: Path,
) -> None:
    here, other = tmp_path / "here", tmp_path / "other"
    fill(here, IDS)
    store.init_store(other, store.store_meta("fake:other", DIM, IDS, 3))
    store.write_shard(other, 0, store.plan_shards(IDS, 3)[0], unit_rows(3, seed=9))
    # Shard and record are consistent with each other, and the ids are the right ones.
    for path_of in (store.shard_path, store.record_path):
        path_of(here, 0).write_bytes(path_of(other, 0).read_bytes())
    # The record names the other store's identity, so it says nothing here.
    assert store.recorded_checksum(here, 0) is None
    assert store.pending_shards(here, IDS) == [0]
    with pytest.raises(store.StoreIncompleteError, match="not the file this store wrote"):
        store.finalize(here)


def test_record_of_another_shard_index_is_not_accepted(tmp_path: Path) -> None:
    ids = [f"img-{i:02d}" for i in range(6)]
    fill(tmp_path, ids)
    store.record_path(tmp_path, 1).write_bytes(store.record_path(tmp_path, 0).read_bytes())
    assert store.recorded_checksum(tmp_path, 1) is None
    assert store.pending_shards(tmp_path, ids) == [1]


def test_replacing_the_identity_file_invalidates_every_shard(tmp_path: Path) -> None:
    fill(tmp_path, IDS)
    other = store.store_meta("fake:other", DIM, IDS, 3)
    (tmp_path / store.STORE_META_NAME).write_text(json.dumps(other, indent=2) + "\n")
    # A run for the model named in the copied file is let in, but finds nothing it can
    # keep: every shard record names the identity the shards were really written under.
    store.init_store(tmp_path, other)
    assert store.pending_shards(tmp_path, IDS) == [0, 1, 2]
    with pytest.raises(store.StoreIncompleteError, match="not the file this store wrote"):
        store.finalize(tmp_path)


def test_directory_with_shards_but_no_identity_is_refused(tmp_path: Path) -> None:
    fill(tmp_path, IDS)
    (tmp_path / store.STORE_META_NAME).unlink()
    # Same ids, same dimension, another model: without the refusal the old shards would
    # simply be relabelled.
    with pytest.raises(store.StoreMismatchError, match="has no store.json but holds"):
        store.init_store(tmp_path, store.store_meta("fake:other", DIM, IDS, 3))


def test_identity_swapped_after_completion_does_not_load(tmp_path: Path) -> None:
    fill(tmp_path, IDS)
    meta = store.store_meta("fake:other", DIM, IDS, 3)
    (tmp_path / store.STORE_META_NAME).write_text(json.dumps(meta, indent=2) + "\n")
    with pytest.raises(store.StoreIncompleteError, match="not the one this store was completed"):
        store.load(tmp_path)


def test_second_writer_is_refused_while_the_first_holds_the_lock(tmp_path: Path) -> None:
    target = tmp_path / "store"
    with store.writer_lock(target):
        with pytest.raises(LockHeldError):
            with store.writer_lock(target):
                pass
    with store.writer_lock(target):  # released again
        pass
    assert not target.exists()  # the lock file sits beside the store, not inside it
