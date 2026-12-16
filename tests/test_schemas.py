from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from dsm import schemas

FIXED_SCHEMAS = {
    "bdd_image_labels": schemas.BDD_IMAGE_LABELS,
    "bdd_objects": schemas.BDD_OBJECTS,
    "scene_semantics": schemas.SCENE_SEMANTICS,
    "embeddings": schemas.embeddings_schema(8),
}


def example_value(dtype: pa.DataType) -> object:
    if pa.types.is_string(dtype):
        return "x"
    if pa.types.is_boolean(dtype):
        return True
    if pa.types.is_integer(dtype):
        return 1
    if pa.types.is_floating(dtype):
        return 0.5
    if pa.types.is_fixed_size_list(dtype):
        return [0.5] * dtype.list_size
    raise AssertionError(f"no example for {dtype}")


def one_row(schema: pa.Schema) -> pa.Table:
    return pa.Table.from_pylist([{f.name: example_value(f.type) for f in schema}], schema=schema)


@pytest.mark.parametrize("name", sorted(FIXED_SCHEMAS))
def test_schema_survives_parquet_round_trip(name: str, tmp_path: Path) -> None:
    schema = FIXED_SCHEMAS[name]
    path = tmp_path / f"{name}.parquet"
    pq.write_table(one_row(schema), path)
    assert pq.read_table(path).schema.equals(schema)


def test_conform_reorders_and_casts() -> None:
    schema = pa.schema([pa.field("a", pa.int32(), nullable=False), pa.field("b", pa.string())])
    table = pa.table({"b": ["x"], "a": pa.array([1], pa.int64())})
    out = schemas.conform(table, schema)
    assert out.schema.equals(schema)


def test_conform_rejects_missing_and_extra_columns() -> None:
    schema = pa.schema([pa.field("a", pa.int32())])
    with pytest.raises(ValueError, match="missing"):
        schemas.conform(pa.table({"z": [1]}), schema)
    with pytest.raises(ValueError, match="extra"):
        schemas.conform(pa.table({"a": [1], "z": [1]}), schema)


def test_conform_rejects_nulls_in_non_nullable_column() -> None:
    schema = pa.schema([pa.field("a", pa.int32(), nullable=False)])
    with pytest.raises(ValueError, match="non-null"):
        schemas.conform(pa.table({"a": pa.array([1, None], pa.int32())}), schema)


def test_box_count_column_name() -> None:
    assert schemas.box_count_column("traffic light") == "n_traffic_light"
