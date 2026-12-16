"""The validation fold inside the training pool."""

import json
from pathlib import Path

import pytest

from dsm.data import folds, splits

IDS = [f"img-{n:05d}" for n in range(5000)]


def test_folds_are_disjoint_cover_everything_and_have_the_asked_size() -> None:
    made = folds.assign(IDS, seed=7, parts=10)
    assert set(made) == set(folds.FOLDS)
    assert set(made["fit"]) | set(made["val"]) == set(IDS)
    assert set(made["fit"]) & set(made["val"]) == set()
    assert 400 < len(made["val"]) < 600  # one in ten of 5,000


def test_an_image_keeps_its_fold_when_other_images_come_or_go() -> None:
    whole = folds.assign(IDS, seed=7, parts=10)
    half = folds.assign(IDS[::2], seed=7, parts=10)
    assert set(half["val"]) == set(whole["val"]) & set(IDS[::2])
    assert folds.assign(list(reversed(IDS)), seed=7, parts=10) == whole


def test_another_seed_gives_another_fold() -> None:
    assert folds.assign(IDS, seed=7, parts=10)["val"] != folds.assign(IDS, seed=8, parts=10)["val"]


def test_bad_inputs_are_refused() -> None:
    with pytest.raises(ValueError, match="at least 2"):
        folds.in_validation("a", seed=1, parts=1)
    with pytest.raises(ValueError, match="duplicate"):
        folds.assign(["a", "a"], seed=1, parts=2)


def test_split_refuses_ids_the_record_was_not_made_from(tmp_path: Path) -> None:
    record = tmp_path / "folds.json"
    record.write_text(json.dumps(folds.build_record(IDS, seed=7, parts=10)))
    assert folds.split(IDS, record) == folds.assign(IDS, seed=7, parts=10)
    with pytest.raises(splits.SplitMismatchError):
        folds.split(IDS[:-1], record)


def test_the_committed_record_is_about_the_training_pool() -> None:
    record = json.loads(folds.DEFAULT_RECORD_PATH.read_text(encoding="utf-8"))
    pool = splits.read_manifest()[folds.ROLE]
    assert record["role"] == folds.ROLE
    assert record["excluded"] == 1
    assert sum(fold["count"] for fold in record["folds"].values()) + 1 == pool["count"]


@pytest.mark.data
def test_the_committed_record_is_reproduced_from_the_store() -> None:
    made = folds.split(splits.load_ids(folds.ROLE))
    others = set(splits.load_ids("dev")) | set(splits.load_ids("test"))
    assert (set(made["fit"]) | set(made["val"])) & others == set()
