"""Store the embedding of every prompt, so that labeling never needs the text encoder again.

One Parquet file per (model, prompt-set version): one row per prompt with its label type,
class, text and embedding. Ensembling happens when the file is read, on a CPU, so trying a
subset of prompts does not require the GPU either.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from dsm.label.prompts import PromptSet
from dsm.label.zeroshot import TextEncoder, ensemble

#: How the stored vectors were computed. "2": every prompt is encoded on its own. Files
#: written before that (no revision recorded) encoded a whole set as one batch, which made
#: the vector of a sentence depend on the other sentences; they are refused.
ENCODING_REVISION = "2"


def _schema(dim: int) -> pa.Schema:
    return pa.schema(
        [
            pa.field("label_type", pa.string(), nullable=False),
            pa.field("class", pa.string(), nullable=False),
            pa.field("prompt", pa.string(), nullable=False),
            pa.field("embedding", pa.list_(pa.float32(), dim), nullable=False),
        ],
        metadata={"prompt_version": "", "model": "", "encoding_revision": ""},
    )


def text_store_path(root: Path, model_slug: str, version: str) -> Path:
    return root / model_slug / f"{version}.parquet"


def write_text_store(
    path: Path, prompt_set: PromptSet, model: str, encode_texts: TextEncoder
) -> int:
    """Embed every prompt of ``prompt_set`` and write the file; return the number of prompts."""
    rows: list[tuple[str, str, str]] = [
        (label_type, name, prompt)
        for label_type in prompt_set.label_types
        for name, prompts in prompt_set.prompts(label_type).items()
        for prompt in prompts
    ]
    embeddings = encode_texts([prompt for _, _, prompt in rows])
    if embeddings.ndim != 2 or len(embeddings) != len(rows):
        raise ValueError(f"expected one embedding per prompt, got shape {embeddings.shape}")
    if not np.isfinite(embeddings).all():
        raise ValueError("the text encoder returned NaN or infinity")
    dim = embeddings.shape[1]
    schema = _schema(dim).with_metadata(
        {
            "prompt_version": prompt_set.version,
            "model": model,
            "encoding_revision": ENCODING_REVISION,
        }
    )
    table = pa.table(
        {
            "label_type": [r[0] for r in rows],
            "class": [r[1] for r in rows],
            "prompt": [r[2] for r in rows],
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


def read_class_matrix(
    path: Path, prompt_set: PromptSet, label_type: str, model: str
) -> tuple[list[str], np.ndarray]:
    """Return ``(classes, matrix)`` for one label type, ensembling the stored prompts.

    The file must have been written by the text encoder ``model``, for this prompt-set
    version, and must hold exactly the prompts the set defines. Text embeddings of another
    model can have the same dimension and would multiply with the image embeddings without
    any error, so the recorded model is the only thing that tells them apart.
    """
    table = pq.read_table(path)
    stored_model = (table.schema.metadata or {}).get(b"model", b"").decode()
    if stored_model != model:
        raise ValueError(f"{path} holds text embeddings of {stored_model!r}, not of {model!r}")
    revision = (table.schema.metadata or {}).get(b"encoding_revision", b"").decode()
    if revision != ENCODING_REVISION:
        raise ValueError(
            f"{path} was written with text encoding revision {revision or 'none'!r}, "
            f"this code reads {ENCODING_REVISION!r}; embed the prompts again"
        )
    stored_version = (table.schema.metadata or {}).get(b"prompt_version", b"").decode()
    if stored_version != prompt_set.version:
        raise ValueError(
            f"{path} holds prompt version {stored_version!r}, not {prompt_set.version!r}"
        )
    dim = table.schema.field("embedding").type.list_size
    matrix = (table["embedding"].combine_chunks().flatten().to_numpy(zero_copy_only=False)).reshape(
        -1, dim
    )
    stored = list(
        zip(
            table["label_type"].to_pylist(),
            table["class"].to_pylist(),
            table["prompt"].to_pylist(),
            strict=True,
        )
    )
    wanted = prompt_set.prompts(label_type)
    classes = list(wanted)
    rows = []
    for name in classes:
        indices = [stored.index((label_type, name, prompt)) for prompt in wanted[name]]
        rows.append(ensemble(matrix[indices]))
    return classes, np.stack(rows)
