"""Store the embedding of every query sentence, so that scoring never needs the text encoder.

One Parquet file per (model, query-set version): one row per sentence with its query and
embedding. The sentences of a query are averaged when the file is read.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from dsm.label.textstore import ENCODING_REVISION
from dsm.label.zeroshot import TextEncoder, ensemble
from dsm.retrieval.queries import QuerySet


def query_store_path(root: Path, model_slug: str, version: str) -> Path:
    return root / model_slug / f"queries-{version}.parquet"


def write_query_store(
    path: Path, query_set: QuerySet, model: str, encode_texts: TextEncoder
) -> int:
    """Embed every sentence of ``query_set`` and write the file; return their number."""
    rows = [(query.id, text) for query in query_set.queries for text in query.texts]
    embeddings = encode_texts([text for _, text in rows])
    if embeddings.ndim != 2 or len(embeddings) != len(rows):
        raise ValueError(f"expected one embedding per sentence, got shape {embeddings.shape}")
    if not np.isfinite(embeddings).all():
        raise ValueError("the text encoder returned NaN or infinity")
    dim = embeddings.shape[1]
    schema = pa.schema(
        [
            pa.field("query_id", pa.string(), nullable=False),
            pa.field("text", pa.string(), nullable=False),
            pa.field("embedding", pa.list_(pa.float32(), dim), nullable=False),
        ],
        metadata={
            "query_version": query_set.version,
            "model": model,
            "encoding_revision": ENCODING_REVISION,
        },
    )
    table = pa.table(
        {
            "query_id": [r[0] for r in rows],
            "text": [r[1] for r in rows],
            "embedding": pa.FixedSizeListArray.from_arrays(
                pa.array(embeddings.astype(np.float32).reshape(-1), pa.float32()), dim
            ),
        },
        schema=schema,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        pq.write_table(table, tmp, compression="zstd")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return len(rows)


def read_query_matrix(path: Path, query_set: QuerySet, model: str) -> np.ndarray:
    """One unit row per query of ``query_set``, in its order.

    The file must have been written by the text encoder ``model``, for this version, and
    hold exactly the sentences the set lists: text embeddings of another model can have the
    same width and would multiply with the image embeddings without any error.
    """
    table = pq.read_table(path)
    meta = {k.decode(): v.decode() for k, v in (table.schema.metadata or {}).items()}
    if meta.get("model") != model:
        raise ValueError(f"{path} holds text embeddings of {meta.get('model')!r}, not of {model!r}")
    if meta.get("encoding_revision") != ENCODING_REVISION:
        raise ValueError(
            f"{path} was written with text encoding revision "
            f"{meta.get('encoding_revision')!r}, this code reads {ENCODING_REVISION!r}"
        )
    if meta.get("query_version") != query_set.version:
        raise ValueError(
            f"{path} holds query version {meta.get('query_version')!r}, not {query_set.version!r}"
        )
    stored = list(zip(table["query_id"].to_pylist(), table["text"].to_pylist(), strict=True))
    wanted = [(query.id, text) for query in query_set.queries for text in query.texts]
    if stored != wanted:
        raise ValueError(f"{path} does not hold the sentences of query set {query_set.version}")
    dim = table.schema.field("embedding").type.list_size
    matrix = (table["embedding"].combine_chunks().flatten().to_numpy(zero_copy_only=False)).reshape(
        -1, dim
    )
    rows, start = [], 0
    for query in query_set.queries:
        rows.append(ensemble(matrix[start : start + len(query.texts)]))
        start += len(query.texts)
    return np.stack(rows)
