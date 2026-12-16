import json
from pathlib import Path

import pytest

from dsm.data.bdd import build_label_tables, build_store_tables, parse_label
from dsm.schemas import BDD_IMAGE_LABELS, BDD_OBJECTS
from tests.factories import make_doc


def test_parse_label_counts_boxes_and_skips_polygons() -> None:
    row, objects = parse_label(make_doc(), "val")
    assert row["image_id"] == "img-0001"
    assert (row["weather"], row["scene"], row["timeofday"]) == ("rainy", "city street", "night")
    assert row["n_boxes"] == 3
    assert row["n_person"] == 2
    assert row["n_traffic_light"] == 1
    assert row["n_car"] == 0
    assert [o["category"] for o in objects] == ["person", "person", "traffic light"]
    assert objects[0]["occluded"] is True
    assert objects[2]["truncated"] is True


def test_parse_label_rejects_unknown_category() -> None:
    doc = make_doc()
    doc["frames"][0]["objects"][0]["category"] = "spaceship"
    with pytest.raises(ValueError, match="unknown box category"):
        parse_label(doc, "val")


def test_parse_label_rejects_multiple_frames() -> None:
    doc = make_doc()
    doc["frames"].append(doc["frames"][0])
    with pytest.raises(ValueError, match="exactly 1 frame"):
        parse_label(doc, "val")


def test_build_label_tables_is_schema_conformant_and_order_independent(tmp_path: Path) -> None:
    for split, names in {"train": ["b", "a", "c"], "val": ["e", "d"]}.items():
        (tmp_path / split).mkdir()
        for name in names:
            (tmp_path / split / f"{name}.json").write_text(json.dumps(make_doc(name)))

    images_1, objects_1 = build_label_tables(tmp_path, splits=("train", "val"), workers=1)
    images_2, objects_2 = build_label_tables(
        tmp_path, splits=("val", "train"), workers=2, chunk_size=1
    )

    assert images_1.schema.equals(BDD_IMAGE_LABELS)
    assert objects_1.schema.equals(BDD_OBJECTS)
    assert images_1["image_id"].to_pylist() == ["a", "b", "c", "d", "e"]
    assert images_1.equals(images_2)
    assert objects_1.equals(objects_2)
    assert objects_1.num_rows == 15


def test_build_label_tables_rejects_duplicate_ids(tmp_path: Path) -> None:
    for split in ("train", "val"):
        (tmp_path / split).mkdir()
        (tmp_path / split / "same.json").write_text(json.dumps(make_doc("same")))
    with pytest.raises(ValueError, match="duplicate image_id"):
        build_label_tables(tmp_path, splits=("train", "val"), workers=1)


def test_parse_label_rejects_countable_category_without_a_box() -> None:
    doc = make_doc()
    del doc["frames"][0]["objects"][0]["box2d"]  # a "person" with no geometry
    with pytest.raises(ValueError, match="has no box2d"):
        parse_label(doc, "val")


@pytest.mark.parametrize("bad", ["false", 0, None])
def test_parse_label_rejects_non_boolean_flags(bad: object) -> None:
    doc = make_doc()
    doc["frames"][0]["objects"][0]["attributes"]["occluded"] = bad
    with pytest.raises(ValueError, match="must be a boolean"):
        parse_label(doc, "val")


@pytest.mark.parametrize("geometry", [{}, {"poly2d": []}, {"poly2d": None}])
def test_parse_label_rejects_lane_object_without_geometry(geometry: dict) -> None:
    doc = make_doc()
    doc["frames"][0]["objects"][-1] = {"category": "lane/single white", "id": 3, **geometry}
    with pytest.raises(ValueError, match="neither box2d nor poly2d"):
        parse_label(doc, "val")


def test_build_label_tables_reads_only_open_splits_unless_told_otherwise(tmp_path: Path) -> None:
    for split in ("train", "val", "test"):
        (tmp_path / split).mkdir()
        (tmp_path / split / f"{split}-1.json").write_text(json.dumps(make_doc(f"{split}-1")))
    images, objects = build_label_tables(tmp_path, workers=1)
    assert sorted(set(images["split_official"].to_pylist())) == ["train", "val"]
    assert "test" not in set(objects["split_official"].to_pylist())
    # Asking for the held-out split by name is refused too, not only left out by default.
    for splits in (("test",), ("train", "val", "test"), ("holdout",)):
        with pytest.raises(ValueError, match="not open"):
            build_label_tables(tmp_path, splits=splits, workers=1)
    everything, _ = build_store_tables(tmp_path, workers=1)
    assert sorted(everything["split_official"].to_pylist()) == ["test", "train", "val"]


def test_build_label_tables_handles_images_without_any_box(tmp_path: Path) -> None:
    (tmp_path / "val").mkdir()
    doc = make_doc("only-lanes")
    doc["frames"][0]["objects"] = [o for o in doc["frames"][0]["objects"] if "poly2d" in o]
    (tmp_path / "val" / "only-lanes.json").write_text(json.dumps(doc))
    images, objects = build_label_tables(tmp_path, splits=("val",), workers=1)
    assert images.num_rows == 1 and images["n_boxes"].to_pylist() == [0]
    assert objects.num_rows == 0
    assert objects.schema.equals(BDD_OBJECTS)
