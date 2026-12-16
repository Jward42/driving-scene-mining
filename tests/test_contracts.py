import pandera.errors
import pyarrow as pa
import pytest

from dsm import contracts
from dsm.data.bdd import parse_label
from dsm.schemas import BDD_IMAGE_LABELS, BDD_OBJECTS, conform
from tests.factories import make_doc


def tables(doc: dict) -> tuple[pa.Table, pa.Table]:
    row, objects = parse_label(doc, "val")
    return (
        conform(pa.Table.from_pylist([row]), BDD_IMAGE_LABELS),
        conform(pa.Table.from_pylist(objects), BDD_OBJECTS),
    )


def test_well_formed_tables_pass() -> None:
    images, objects = tables(make_doc())
    contracts.validate(images, contracts.BDD_IMAGE_LABELS_CONTRACT)
    contracts.validate(objects, contracts.BDD_OBJECTS_CONTRACT)


def test_unknown_weather_value_is_rejected() -> None:
    images, _ = tables(make_doc(weather="hail"))
    with pytest.raises(pandera.errors.SchemaErrors) as err:
        contracts.validate(images, contracts.BDD_IMAGE_LABELS_CONTRACT)
    assert "weather" in str(err.value)


def test_box_count_must_match_category_counts() -> None:
    images, _ = tables(make_doc())
    broken = images.set_column(
        images.schema.get_field_index("n_boxes"), "n_boxes", pa.array([99], pa.int32())
    )
    with pytest.raises(pandera.errors.SchemaErrors) as err:
        contracts.validate(broken, contracts.BDD_IMAGE_LABELS_CONTRACT)
    assert "n_boxes must equal" in str(err.value)


def test_duplicate_image_id_is_rejected() -> None:
    images, _ = tables(make_doc())
    doubled = pa.concat_tables([images, images])
    with pytest.raises(pandera.errors.SchemaErrors):
        contracts.validate(doubled, contracts.BDD_IMAGE_LABELS_CONTRACT)


def test_inverted_box_is_rejected() -> None:
    doc = make_doc()
    doc["frames"][0]["objects"][0]["box2d"] = {"x1": 50.0, "y1": 2.0, "x2": 3.0, "y2": 4.0}
    _, objects = tables(doc)
    with pytest.raises(pandera.errors.SchemaErrors) as err:
        contracts.validate(objects, contracts.BDD_OBJECTS_CONTRACT)
    assert "x2 must not be left of x1" in str(err.value)
    assert "in_range" not in str(err.value)


def test_out_of_frame_box_is_rejected() -> None:
    doc = make_doc()
    doc["frames"][0]["objects"][0]["box2d"] = {"x1": 5.0, "y1": 6.0, "x2": 5000.0, "y2": 8.0}
    _, objects = tables(doc)
    with pytest.raises(pandera.errors.SchemaErrors) as err:
        contracts.validate(objects, contracts.BDD_OBJECTS_CONTRACT)
    assert "in_range" in str(err.value)
    assert "must not be" not in str(err.value)


def test_box_counts_match_passes_and_detects_a_dropped_box() -> None:
    images, objects = tables(make_doc())
    contracts.check_box_counts_match(images, objects)
    with pytest.raises(ValueError, match="disagree for 1"):
        contracts.check_box_counts_match(images, objects.slice(1))


def test_box_counts_match_detects_a_box_filed_under_another_split() -> None:
    images, objects = tables(make_doc())
    moved = objects.set_column(
        objects.schema.get_field_index("split_official"),
        objects.schema.field("split_official"),
        pa.array(["test", *objects["split_official"].to_pylist()[1:]], pa.string()),
    )
    contracts.validate(moved, contracts.BDD_OBJECTS_CONTRACT)  # each row alone is still valid
    with pytest.raises(ValueError, match="disagree for 2"):
        contracts.check_box_counts_match(images, moved)


def test_box_counts_match_detects_an_extra_box() -> None:
    images, objects = tables(make_doc())
    with pytest.raises(ValueError, match="disagree"):
        contracts.check_box_counts_match(images, pa.concat_tables([objects, objects.slice(0, 1)]))
