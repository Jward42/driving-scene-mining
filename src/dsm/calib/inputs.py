"""Zero-shot scores of one data role next to its ground truth, as the later steps need them."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from dsm.data import splits
from dsm.embed import store
from dsm.embed.spec import ModelSpec
from dsm.eval import metrics
from dsm.label import textstore
from dsm.label.prompts import LABEL_TYPES, UNDEFINED, PromptSet, scoreable_classes
from dsm.label.zeroshot import similarities


@dataclass(frozen=True)
class Scored:
    """One label type of one role: the images whose ground truth is not ``undefined``."""

    image_ids: list[str]
    classes: list[str]
    scores: np.ndarray  # [n_images, n_classes] cosine similarity with each class
    y: np.ndarray  # index of the true class
    n_undefined: int  # images of the role left out because their truth is ``undefined``


def load_role(
    role: str,
    spec: ModelSpec,
    embeddings_root: Path,
    prompt_set: PromptSet,
    text_path: Path,
) -> dict[str, Scored]:
    """Score every image of ``role`` against the classes of every label type.

    Reads the role's embeddings and labels; the test role stays locked, because nothing here
    passes the unlock. The store must be the one of ``spec`` and list the images of the
    label table in the same order: a directory name is not evidence of either.
    """
    store_dir = embeddings_root / spec.slug / role
    ids, embeddings = store.load(store_dir, model_id=spec.model_id)
    table = splits.load_labels("image_labels", role)
    if table["image_id"].to_pylist() != ids:
        raise ValueError(f"{store_dir} and the {role} labels list different images")
    out = {}
    for label_type in LABEL_TYPES:
        classes = list(scoreable_classes(label_type))
        stored_classes, matrix = textstore.read_class_matrix(
            text_path, prompt_set, label_type, spec.text_model_id
        )
        if stored_classes != classes:
            raise ValueError(f"{text_path} lists other {label_type} classes than the label tables")
        labels = table[label_type].to_pylist()
        keep = np.array([label != UNDEFINED for label in labels], dtype=bool)
        out[label_type] = Scored(
            image_ids=[i for i, use in zip(ids, keep, strict=True) if use],
            classes=classes,
            scores=similarities(embeddings[keep], matrix),
            y=metrics.encode([label for label in labels if label != UNDEFINED], classes),
            n_undefined=int((~keep).sum()),
        )
    return out
