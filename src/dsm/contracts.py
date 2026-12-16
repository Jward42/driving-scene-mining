"""Data contracts: value-level rules for the tables this project writes.

:mod:`dsm.schemas` fixes column names and types. The contracts here go one step further and
state which *values* are legal (allowed categories, non-negative counts, unique keys,
coordinates inside the image). A table that breaks its contract is rejected where it is
produced, with a report of the failing rows, instead of corrupting statistics downstream.
"""

from __future__ import annotations

import pandas as pd
import pandera.pandas as pa
import pyarrow

from dsm.schemas import BDD_BOX_CATEGORIES, box_count_column

BDD_WEATHER = ("clear", "overcast", "partly cloudy", "rainy", "snowy", "foggy", "undefined")
BDD_SCENE = (
    "city street",
    "highway",
    "residential",
    "parking lot",
    "tunnel",
    "gas stations",
    "undefined",
)
BDD_TIMEOFDAY = ("daytime", "night", "dawn/dusk", "undefined")
BDD_SPLITS = ("train", "val", "test")

#: BDD100K images are 1280 x 720; box corners may touch the border.
BDD_IMAGE_WIDTH = 1280
BDD_IMAGE_HEIGHT = 720
_BORDER_TOLERANCE_PX = 1.0


def _count_column() -> pa.Column:
    return pa.Column(int, pa.Check.ge(0))


BDD_IMAGE_LABELS_CONTRACT = pa.DataFrameSchema(
    {
        "image_id": pa.Column(str, pa.Check.str_length(min_value=1), unique=True),
        "split_official": pa.Column(str, pa.Check.isin(BDD_SPLITS)),
        "weather": pa.Column(str, pa.Check.isin(BDD_WEATHER)),
        "scene": pa.Column(str, pa.Check.isin(BDD_SCENE)),
        "timeofday": pa.Column(str, pa.Check.isin(BDD_TIMEOFDAY)),
        "n_boxes": _count_column(),
        **{box_count_column(c): _count_column() for c in BDD_BOX_CATEGORIES},
    },
    checks=pa.Check(
        lambda df: (
            df["n_boxes"] == df[[box_count_column(c) for c in BDD_BOX_CATEGORIES]].sum(axis=1)
        ),
        error="n_boxes must equal the sum of the per-category counts",
    ),
    strict=True,
    coerce=False,
)

BDD_OBJECTS_CONTRACT = pa.DataFrameSchema(
    {
        "image_id": pa.Column(str, pa.Check.str_length(min_value=1)),
        "split_official": pa.Column(str, pa.Check.isin(BDD_SPLITS)),
        "category": pa.Column(str, pa.Check.isin(BDD_BOX_CATEGORIES)),
        "x1": pa.Column(float, pa.Check.in_range(-_BORDER_TOLERANCE_PX, BDD_IMAGE_WIDTH + 1.0)),
        "y1": pa.Column(float, pa.Check.in_range(-_BORDER_TOLERANCE_PX, BDD_IMAGE_HEIGHT + 1.0)),
        "x2": pa.Column(float, pa.Check.in_range(-_BORDER_TOLERANCE_PX, BDD_IMAGE_WIDTH + 1.0)),
        "y2": pa.Column(float, pa.Check.in_range(-_BORDER_TOLERANCE_PX, BDD_IMAGE_HEIGHT + 1.0)),
        "occluded": pa.Column(bool),
        "truncated": pa.Column(bool),
    },
    checks=[
        pa.Check(lambda df: df["x2"] >= df["x1"], error="x2 must not be left of x1"),
        pa.Check(lambda df: df["y2"] >= df["y1"], error="y2 must not be above y1"),
    ],
    strict=True,
    coerce=False,
)


def validate(table: pyarrow.Table, contract: pa.DataFrameSchema) -> None:
    """Raise ``pandera.errors.SchemaErrors`` listing every violated rule in ``table``."""
    frame: pd.DataFrame = table.to_pandas()
    for name in frame.columns:
        if pd.api.types.is_integer_dtype(frame[name]):
            frame[name] = frame[name].astype("int64")
        elif pd.api.types.is_float_dtype(frame[name]):
            frame[name] = frame[name].astype("float64")
    contract.validate(frame, lazy=True)


def check_box_counts_match(images: pyarrow.Table, objects: pyarrow.Table) -> None:
    """Raise if the per-image box counts disagree with the rows of the box table.

    The two tables are written separately; this ties them together, so a box row lost or
    duplicated after the counts were taken cannot go unnoticed. The official split is part
    of the comparison: a box row that names a different split than its image is an error.
    """
    keys = ["image_id", "split_official", "category"]
    grouped = objects.group_by(keys).aggregate([([], "count_all")])
    actual = dict(
        zip(
            zip(*(grouped[k].to_pylist() for k in keys), strict=True),
            grouped["count_all"].to_pylist(),
            strict=True,
        )
    )
    expected: dict[tuple[str, ...], int] = {}
    image_ids = images["image_id"].to_pylist()
    image_splits = images["split_official"].to_pylist()
    for category in BDD_BOX_CATEGORIES:
        counts = images[box_count_column(category)].to_pylist()
        for image_id, split, n in zip(image_ids, image_splits, counts, strict=True):
            if n:
                expected[(image_id, split, category)] = n
    if actual != expected:
        differing = sorted(
            key for key in actual.keys() | expected.keys() if actual.get(key) != expected.get(key)
        )
        raise ValueError(
            f"box table and per-image counts disagree for {len(differing)} "
            f"(image, split, category) groups, e.g. {differing[:3]}"
        )
