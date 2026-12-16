import fcntl
import hashlib
import json
import os
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from dsm.data import splits
from dsm.data.bdd import parse_label
from dsm.locking import LockHeldError
from dsm.schemas import BDD_IMAGE_LABELS, BDD_OBJECTS, conform
from tests.factories import make_doc

OFFICIAL = {"a": "train", "b": "train", "c": "val", "d": "test", "e": "test"}


def reseal(artifact_dir: Path) -> None:
    """Make the store manifest describe the files as they are now.

    Tests use it to model a store that was *built* wrong, as opposed to one whose files were
    replaced after it was published. The second case is caught by the store manifest; the
    first must still be caught by the checks behind it.
    """
    files = {
        p.relative_to(artifact_dir).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(artifact_dir.rglob("*.parquet"))
    }
    (artifact_dir / splits.STORE_MANIFEST_NAME).write_text(json.dumps({"files": files}))


def official_table(mapping: dict[str, str]) -> pa.Table:
    return pa.table({"image_id": list(mapping), "split_official": list(mapping.values())})


@pytest.fixture
def store(tmp_path: Path) -> dict[str, Path]:
    """A complete on-disk layout: role table, per-role label files, manifest."""
    image_rows, object_rows = [], []
    for image_id, official in OFFICIAL.items():
        row, objects = parse_label(make_doc(image_id), official)
        image_rows.append(row)
        object_rows.extend(objects)
    images = conform(pa.Table.from_pylist(image_rows, schema=BDD_IMAGE_LABELS), BDD_IMAGE_LABELS)
    objects = conform(pa.Table.from_pylist(object_rows, schema=BDD_OBJECTS), BDD_OBJECTS)
    roles = splits.assign_roles(images)
    artifact_dir = tmp_path / "artifacts"
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(splits.build_manifest(roles)))
    splits.write_role_tables(images, objects, roles, artifact_dir)
    return {"artifact_dir": artifact_dir, "manifest": manifest, "log": tmp_path / "access.jsonl"}


def test_roles_are_disjoint_and_cover_everything() -> None:
    table = splits.assign_roles(official_table(OFFICIAL))
    by_role = {role: set(splits._ids(table, role)) for role in splits.ROLES}
    assert by_role == {"probe_train": {"a", "b"}, "dev": {"c"}, "test": {"d", "e"}}
    all_ids = [i for ids in by_role.values() for i in ids]
    assert len(all_ids) == len(set(all_ids)) == len(OFFICIAL)


def test_assignment_does_not_depend_on_input_order() -> None:
    forward = splits.assign_roles(official_table(OFFICIAL))
    backward = splits.assign_roles(official_table(dict(reversed(OFFICIAL.items()))))
    assert forward.equals(backward)
    assert splits.build_manifest(forward) == splits.build_manifest(backward)


def test_duplicate_image_is_rejected() -> None:
    table = pa.table({"image_id": ["a", "a"], "split_official": ["train", "val"]})
    with pytest.raises(splits.SplitMismatchError, match="more than once"):
        splits.assign_roles(table)


def test_unknown_official_split_is_rejected() -> None:
    with pytest.raises(ValueError, match="without a role"):
        splits.assign_roles(official_table({"a": "holdout"}))


@pytest.mark.parametrize("bad_id", ["a\nb", "a\n", "a b", " a", ""])
def test_id_with_whitespace_is_rejected(bad_id: str) -> None:
    # "a\nb" + "c" and "a" + "b\nc" would hash identically if such ids were allowed. The
    # trailing-newline case is separate: a pattern ending in "$" accepts it.
    with pytest.raises(splits.SplitMismatchError, match="malformed"):
        splits.assign_roles(official_table({bad_id: "train", "c": "train"}))


def test_manifest_detects_a_moved_image(tmp_path: Path) -> None:
    table = splits.assign_roles(official_table(OFFICIAL))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(splits.build_manifest(table)))
    splits.verify_manifest(table, manifest)
    moved = splits.assign_roles(official_table(OFFICIAL | {"c": "test"}))
    with pytest.raises(splits.SplitMismatchError, match="splits differ"):
        splits.verify_manifest(moved, manifest)


def test_manifest_rejects_an_appended_row_with_unknown_role(tmp_path: Path) -> None:
    table = splits.assign_roles(official_table(OFFICIAL))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(splits.build_manifest(table)))
    extra = pa.table({"image_id": ["z"], "role": ["shadow"]}, schema=splits.SPLITS_SCHEMA)
    with pytest.raises(splits.SplitMismatchError, match="unknown roles"):
        splits.verify_manifest(pa.concat_tables([table, extra]), manifest)


def test_load_ids_is_open_for_every_role_and_verified(store: dict[str, Path]) -> None:
    kwargs = {"artifact_dir": store["artifact_dir"], "manifest_path": store["manifest"]}
    assert splits.load_ids("dev", **kwargs) == ["c"]
    assert splits.load_ids("test", **kwargs) == ["d", "e"]
    with pytest.raises(ValueError, match="unknown role"):
        splits.load_ids("validation", **kwargs)


def test_load_ids_rejects_a_role_table_that_drifted_from_the_manifest(
    store: dict[str, Path],
) -> None:
    # A stale file that puts a held-out image into dev must not be served.
    drifted = splits.assign_roles(official_table(OFFICIAL | {"d": "val"}))
    pq.write_table(drifted, splits.splits_path(store["artifact_dir"]))
    kwargs = {"artifact_dir": store["artifact_dir"], "manifest_path": store["manifest"]}
    with pytest.raises(splits.StoreIntegrityError, match="not the file published"):
        splits.load_ids("dev", **kwargs)
    reseal(store["artifact_dir"])  # even a store built this way must be refused
    with pytest.raises(splits.SplitMismatchError, match="do not match"):
        splits.load_ids("dev", **kwargs)


def test_ids_read_back_are_checked_for_syntax() -> None:
    with pytest.raises(splits.SplitMismatchError, match="malformed"):
        splits._verify_role_ids(["a\n"], "dev", Path("unused.json"))


def test_open_roles_load_labels_without_logging(store: dict[str, Path]) -> None:
    table = splits.load_labels(
        "image_labels",
        "dev",
        artifact_dir=store["artifact_dir"],
        manifest_path=store["manifest"],
        access_log=store["log"],
    )
    assert table["image_id"].to_pylist() == ["c"]
    assert not store["log"].exists()


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"unlock_test": True},
        {"unlock_test": True, "purpose": "   "},
        {"unlock_test": "false", "purpose": "final numbers"},
        {"unlock_test": 1, "purpose": "final numbers"},
        {"purpose": "final numbers"},
    ],
)
def test_test_labels_stay_locked_without_a_proper_unlock(
    store: dict[str, Path], kwargs: dict
) -> None:
    with pytest.raises(splits.TestSetLockedError):
        splits.load_labels(
            "image_labels",
            "test",
            artifact_dir=store["artifact_dir"],
            manifest_path=store["manifest"],
            access_log=store["log"],
            **kwargs,
        )
    assert not store["log"].exists()


def test_unlocked_test_read_is_logged_once(store: dict[str, Path]) -> None:
    table = splits.load_labels(
        "objects",
        "test",
        artifact_dir=store["artifact_dir"],
        manifest_path=store["manifest"],
        access_log=store["log"],
        unlock_test=True,
        purpose="  final zero-shot numbers ",
    )
    assert set(table["image_id"].to_pylist()) == {"d", "e"}
    entries = [json.loads(line) for line in store["log"].read_text().splitlines()]
    assert len(entries) == 1
    assert entries[0]["purpose"] == "final zero-shot numbers"
    assert entries[0]["kind"] == "objects"


def test_failed_test_read_is_not_logged(store: dict[str, Path]) -> None:
    splits.labels_path("image_labels", "test", store["artifact_dir"]).unlink()
    with pytest.raises(FileNotFoundError):
        splits.load_labels(
            "image_labels",
            "test",
            artifact_dir=store["artifact_dir"],
            manifest_path=store["manifest"],
            access_log=store["log"],
            unlock_test=True,
            purpose="final numbers",
        )
    assert not store["log"].exists()


def test_label_file_holding_another_roles_rows_is_rejected(store: dict[str, Path]) -> None:
    # Overwrite the dev label file with the test one: dev readers must not get test labels.
    test_file = splits.labels_path("image_labels", "test", store["artifact_dir"])
    dev_file = splits.labels_path("image_labels", "dev", store["artifact_dir"])
    dev_file.write_bytes(test_file.read_bytes())
    kwargs = {
        "artifact_dir": store["artifact_dir"],
        "manifest_path": store["manifest"],
        "access_log": store["log"],
    }
    with pytest.raises(splits.StoreIntegrityError):
        splits.load_labels("image_labels", "dev", **kwargs)
    reseal(store["artifact_dir"])
    with pytest.raises(splits.SplitMismatchError):
        splits.load_labels("image_labels", "dev", **kwargs)


@pytest.mark.parametrize("kind", ["./image_labels", "image_labels/../objects", "", "labels"])
def test_unknown_label_kind_is_rejected_before_any_file_is_opened(
    store: dict[str, Path], kind: str
) -> None:
    with pytest.raises(ValueError, match="unknown label kind"):
        splits.load_labels(
            kind,  # type: ignore[arg-type]
            "dev",
            artifact_dir=store["artifact_dir"],
            manifest_path=store["manifest"],
        )


@pytest.mark.parametrize("tamper", ["empty", "other_role"])
def test_box_file_that_disagrees_with_the_image_labels_is_rejected(
    store: dict[str, Path], tamper: str
) -> None:
    dev_file = splits.labels_path("objects", "dev", store["artifact_dir"])
    if tamper == "empty":
        pq.write_table(pq.read_table(dev_file).slice(0, 0), dev_file)
    else:
        test_file = splits.labels_path("objects", "test", store["artifact_dir"])
        dev_file.write_bytes(test_file.read_bytes())
    reseal(store["artifact_dir"])
    with pytest.raises(splits.SplitMismatchError, match="box counts"):
        splits.load_labels(
            "objects", "dev", artifact_dir=store["artifact_dir"], manifest_path=store["manifest"]
        )


def _snapshot(directory: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(directory)): p.read_bytes() for p in directory.rglob("*") if p.is_file()
    }


def _tables(mapping: dict[str, str]) -> tuple[pa.Table, pa.Table]:
    image_rows, object_rows = [], []
    for image_id, official in mapping.items():
        row, objects = parse_label(make_doc(image_id), official)
        image_rows.append(row)
        object_rows.extend(objects)
    return (
        conform(pa.Table.from_pylist(image_rows, schema=BDD_IMAGE_LABELS), BDD_IMAGE_LABELS),
        conform(pa.Table.from_pylist(object_rows, schema=BDD_OBJECTS), BDD_OBJECTS),
    )


def test_box_row_without_a_role_fails_before_anything_is_written(store: dict[str, Path]) -> None:
    before = _snapshot(store["artifact_dir"])
    images, objects = _tables(OFFICIAL)
    _, stray = _tables({"zz": "val"})
    with pytest.raises(splits.SplitMismatchError, match="without a role"):
        splits.write_role_tables(
            images,
            pa.concat_tables([objects, stray]),
            splits.assign_roles(images),
            store["artifact_dir"],
        )
    assert _snapshot(store["artifact_dir"]) == before
    assert not list(store["artifact_dir"].rglob("*.tmp"))


def test_write_failure_part_way_leaves_the_previous_files_untouched(
    store: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    before = _snapshot(store["artifact_dir"])
    # A rebuild with different label content for the same ids.
    images, objects = _tables(OFFICIAL)
    objects = objects.slice(0, objects.num_rows - 1)
    real_write = pq.write_table
    calls = 0

    def failing_write(table: pa.Table, where: Path, **kwargs: object) -> None:
        nonlocal calls
        calls += 1
        if calls == 5:  # after the role table and the image-label files, mid-way in the boxes
            Path(where).write_bytes(b"half a file")  # bytes reached the disk, then it filled up
            raise OSError("disk full")
        real_write(table, where, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(pq, "write_table", failing_write)
    with pytest.raises(OSError, match="disk full"):
        splits.write_role_tables(
            images, objects, splits.assign_roles(images), store["artifact_dir"]
        )
    assert _snapshot(store["artifact_dir"]) == before
    assert not list(store["artifact_dir"].rglob("*.tmp"))
    # The previous build is still published and readable.
    splits.load_labels(
        "objects", "dev", artifact_dir=store["artifact_dir"], manifest_path=store["manifest"]
    )


def test_failure_while_switching_files_never_yields_a_readable_mixture(
    store: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    # The case counts cannot catch: same ids, same number of boxes per image, but the
    # rebuilt labels say something else. The switch fails after the image labels were
    # replaced and before the box files were.
    images, objects = _tables(OFFICIAL)
    relabelled = images.set_column(
        images.schema.get_field_index("weather"),
        images.schema.field("weather"),
        pa.array(["snowy"] * images.num_rows, pa.string()),
    )
    real_replace = os.replace

    def failing_replace(src: Path, dst: Path) -> None:
        if Path(dst).parent.name == "objects":
            raise OSError("interrupted")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", failing_replace)
    with pytest.raises(OSError, match="interrupted"):
        splits.write_role_tables(
            relabelled, objects, splits.assign_roles(images), store["artifact_dir"]
        )
    monkeypatch.undo()
    assert not list(store["artifact_dir"].rglob("*.tmp"))

    kwargs = {"artifact_dir": store["artifact_dir"], "manifest_path": store["manifest"]}
    # New image labels sit next to old box files. Nothing may be served from that state.
    for kind in ("image_labels", "objects"):
        with pytest.raises(splits.StoreIntegrityError, match="missing"):
            splits.load_labels(kind, "dev", **kwargs)  # type: ignore[arg-type]
    with pytest.raises(splits.StoreIntegrityError, match="missing"):
        splits.load_ids("dev", **kwargs)

    # A rebuild that completes publishes one consistent generation again.
    splits.write_role_tables(
        relabelled, objects, splits.assign_roles(images), store["artifact_dir"]
    )
    assert splits.load_labels("image_labels", "dev", **kwargs)["weather"].to_pylist() == ["snowy"]
    assert splits.load_labels("objects", "dev", **kwargs).num_rows == 3


def test_second_writer_is_refused_while_the_first_holds_the_lock(store: dict[str, Path]) -> None:
    before = _snapshot(store["artifact_dir"])
    images, objects = _tables(OFFICIAL)
    lock_path = store["artifact_dir"].with_name(store["artifact_dir"].name + ".lock")
    with open(lock_path, "w") as first:
        fcntl.flock(first, fcntl.LOCK_EX)
        with pytest.raises(LockHeldError):
            splits.write_role_tables(
                images, objects, splits.assign_roles(images), store["artifact_dir"]
            )
    assert _snapshot(store["artifact_dir"]) == before


def test_rebuilding_identical_inputs_reproduces_identical_files(store: dict[str, Path]) -> None:
    # The store manifest holds content hashes, so it must not introduce run-to-run noise:
    # DVC would otherwise see changed outputs and re-run everything downstream.
    before = _snapshot(store["artifact_dir"])
    images, objects = _tables(OFFICIAL)
    splits.write_role_tables(images, objects, splits.assign_roles(images), store["artifact_dir"])
    assert _snapshot(store["artifact_dir"]) == before
    assert splits.STORE_MANIFEST_NAME in before


@pytest.mark.data
def test_roles_on_disk_match_the_committed_manifest() -> None:
    """Integration check against the real artifacts and the manifest in the repository."""
    roles = pq.read_table(splits.splits_path())
    splits.verify_manifest(roles)
    manifest = splits.read_manifest()
    for role in splits.OPEN_ROLES:
        # Read the files directly, so these properties are checked independently of the
        # verification that load_labels performs.
        images = pq.read_table(splits.labels_path("image_labels", role))
        objects = pq.read_table(splits.labels_path("objects", role), columns=["image_id"])
        assert images.num_rows == manifest[role]["count"]
        assert objects.num_rows == sum(images["n_boxes"].to_pylist())
        assert set(images["split_official"].to_pylist()) == {splits.ROLE_TO_OFFICIAL[role]}
        assert splits.load_labels("objects", role).num_rows == objects.num_rows
