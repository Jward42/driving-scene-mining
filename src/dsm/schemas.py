"""Table schemas of the pipeline.

Every table written to disk is declared here once, so that writers and readers agree on
column names, types and keys before any data exists. Writers call :func:`conform` so a
table that drifts from its declared schema fails loudly at write time instead of silently
at query time.
"""

from __future__ import annotations

import pyarrow as pa

# --- BDD100K ground truth (used for evaluation only, never as model input) -----------------

#: Object categories that carry a 2D box in the BDD100K per-image label files.
BDD_BOX_CATEGORIES: tuple[str, ...] = (
    "person",
    "rider",
    "car",
    "truck",
    "bus",
    "train",
    "motor",
    "bike",
    "traffic light",
    "traffic sign",
)


def box_count_column(category: str) -> str:
    """Column name holding the per-image count of one box category."""
    return "n_" + category.replace(" ", "_")


#: One row per image: image-level attributes plus per-category box counts.
BDD_IMAGE_LABELS = pa.schema(
    [
        pa.field("image_id", pa.string(), nullable=False),
        pa.field("split_official", pa.string(), nullable=False),
        pa.field("weather", pa.string(), nullable=False),
        pa.field("scene", pa.string(), nullable=False),
        pa.field("timeofday", pa.string(), nullable=False),
        pa.field("n_boxes", pa.int32(), nullable=False),
        *[pa.field(box_count_column(c), pa.int32(), nullable=False) for c in BDD_BOX_CATEGORIES],
    ]
)

#: One row per 2D box.
BDD_OBJECTS = pa.schema(
    [
        pa.field("image_id", pa.string(), nullable=False),
        pa.field("split_official", pa.string(), nullable=False),
        pa.field("category", pa.string(), nullable=False),
        pa.field("x1", pa.float32(), nullable=False),
        pa.field("y1", pa.float32(), nullable=False),
        pa.field("x2", pa.float32(), nullable=False),
        pa.field("y2", pa.float32(), nullable=False),
        pa.field("occluded", pa.bool_(), nullable=False),
        pa.field("truncated", pa.bool_(), nullable=False),
    ]
)

# --- Embeddings and labels ------------------------------------------------------------------


def embeddings_schema(dim: int) -> pa.Schema:
    """One row per image: an L2-normalised image embedding of fixed width ``dim``."""
    return pa.schema(
        [
            pa.field("image_id", pa.string(), nullable=False),
            pa.field("embedding", pa.list_(pa.float32(), dim), nullable=False),
        ]
    )


#: One row per (image, label type): the automatic label and how much to trust it.
SCENE_SEMANTICS = pa.schema(
    [
        pa.field("image_id", pa.string(), nullable=False),
        pa.field("label_type", pa.string(), nullable=False),  # weather | timeofday | scene
        pa.field("label", pa.string(), nullable=False),
        pa.field("confidence", pa.float32(), nullable=False),  # calibrated, in [0, 1]
        pa.field("margin", pa.float32(), nullable=False),  # top-1 minus top-2 probability
        pa.field("auto_accepted", pa.bool_(), nullable=False),
        pa.field("model_id", pa.string(), nullable=False),
        pa.field("prompt_version", pa.string(), nullable=False),
    ]
)


def conform(table: pa.Table, schema: pa.Schema) -> pa.Table:
    """Return ``table`` cast to ``schema``, raising if columns are missing, extra or null.

    Column order follows ``schema``. Extra columns are an error rather than dropped, so a
    writer cannot quietly add a column that readers do not know about.
    """
    missing = [n for n in schema.names if n not in table.column_names]
    extra = [n for n in table.column_names if n not in schema.names]
    if missing or extra:
        raise ValueError(f"schema mismatch: missing={missing} extra={extra}")
    out = table.select(schema.names).cast(schema, safe=True)
    for field in schema:
        if not field.nullable and out[field.name].null_count:
            raise ValueError(f"column {field.name!r} is declared non-null but contains nulls")
    return out
