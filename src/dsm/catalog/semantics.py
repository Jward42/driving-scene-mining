"""Automatic scene labels as a table: one row per image and label type.

This is the table a consumer of the labels reads. It holds what the zero-shot step decided
(``label``), how sure it was under the fitted scale (``confidence``, ``margin``), and
whether one named acceptance rule would take the label without review (``auto_accepted``).
Nothing is fitted here: scale and thresholds are the frozen ones of the calibration and the
triage records.

``auto_accepted`` is the record of the decision. It is made in double precision, and the
table stores ``confidence`` in single precision: for a label whose confidence sits on its
threshold, comparing the stored number with the threshold again can come out the other
way. A consumer filters on ``auto_accepted`` and does not derive it.

Images are scored all at once. The triage step scored only the images with a defined ground
truth; a matrix product of some rows need not equal the same rows of the whole product to
the last bit, and acceptance is an exact comparison. On the two open roles both give the
same label and the same decision for every image (``tests/test_scene_labels_data.py``); nothing
guarantees it for other images.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pyarrow as pa

from dsm.calib import temperature
from dsm.label.zeroshot import predict, similarities
from dsm.schemas import SCENE_SEMANTICS, conform
from dsm.triage.policy import Policy


@dataclass(frozen=True)
class LabelType:
    """What labeling one label type takes as given."""

    classes: Sequence[str]
    class_matrix: np.ndarray  # one unit row per class
    scale: float  # the fitted confidence scale
    policy: Policy  # the acceptance rule that fills ``auto_accepted``


def label_images(
    image_ids: Sequence[str],
    embeddings: np.ndarray,
    label_types: Mapping[str, LabelType],
    *,
    model_id: str,
    prompt_version: str,
) -> pa.Table:
    """Label every image for every label type; rows are ordered by label type, then image."""
    if len(image_ids) != len(embeddings):
        raise ValueError("need one embedding per image id")
    if len(set(image_ids)) != len(image_ids):
        raise ValueError("image ids repeat")
    columns: dict[str, list[object]] = {name: [] for name in SCENE_SEMANTICS.names}
    for name, given in label_types.items():
        if len(given.classes) != len(given.class_matrix) or len(given.classes) < 2:
            raise ValueError(f"{name}: need one class-matrix row per class and two classes")
        if len(given.policy.thresholds) != len(given.classes):
            raise ValueError(f"{name}: the acceptance rule holds thresholds for other classes")
        scores = similarities(embeddings, given.class_matrix)
        predicted = predict(scores)
        probabilities = np.exp(temperature.log_probabilities(scores, given.scale))
        ranked = np.sort(probabilities, axis=1)
        confidence = probabilities[np.arange(len(predicted)), predicted]
        columns["image_id"] += list(image_ids)
        columns["label_type"] += [name] * len(image_ids)
        columns["label"] += [given.classes[k] for k in predicted]
        columns["confidence"] += confidence.tolist()
        columns["margin"] += (ranked[:, -1] - ranked[:, -2]).tolist()
        columns["auto_accepted"] += given.policy.accepts(confidence, predicted).tolist()
        columns["model_id"] += [model_id] * len(image_ids)
        columns["prompt_version"] += [prompt_version] * len(image_ids)
    return conform(pa.table(columns), SCENE_SEMANTICS)
