"""What a faster run did to the embeddings and to the labels made from them.

Two runs embedded the same images. Their embeddings are compared image by image, and so are
the zero-shot labels both give with the frozen prompts. The comparison is paired: an image
whose label did not change cannot change the accuracy, so the count of changed labels says
more than two accuracies side by side.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from dsm.eval import metrics
from dsm.label.prompts import UNDEFINED
from dsm.label.zeroshot import predict, similarities


@dataclass(frozen=True)
class CosineStats:
    n: int
    minimum: float
    first_percentile: float
    median: float


def cosine_stats(a: np.ndarray, b: np.ndarray) -> CosineStats:
    """Cosine similarity between corresponding rows of ``a`` and ``b``.

    Stored rows have unit length only as far as single precision goes, so the product of
    two rows is divided by both lengths: a row compared with itself gives one.
    """
    if a.shape != b.shape or a.ndim != 2 or not len(a):
        raise ValueError(f"need two non-empty matrices of one shape, got {a.shape} and {b.shape}")
    wide_a, wide_b = a.astype(np.float64), b.astype(np.float64)
    lengths = np.linalg.norm(wide_a, axis=1) * np.linalg.norm(wide_b, axis=1)
    if not np.all(lengths > 0):
        raise ValueError("a row of length zero has no direction to compare")
    cosine = (wide_a * wide_b).sum(axis=1) / lengths
    return CosineStats(
        n=len(cosine),
        minimum=float(cosine.min()),
        first_percentile=float(np.percentile(cosine, 1)),
        median=float(np.median(cosine)),
    )


@dataclass(frozen=True)
class LabelComparison:
    label_type: str
    n_scored: int  # images with a defined ground truth
    accuracy: float
    macro_f1: float
    reference_accuracy: float
    reference_macro_f1: float
    changed: int  # scored images whose label differs from the reference run's
    changed_to_right: int
    changed_to_wrong: int

    @property
    def accuracy_change_points(self) -> float:
        return 100 * (self.accuracy - self.reference_accuracy)


def compare_labels(
    label_type: str,
    classes: Sequence[str],
    class_matrix: np.ndarray,
    truth: Sequence[str],
    embeddings: np.ndarray,
    reference: np.ndarray,
) -> LabelComparison:
    """Label the same images from two sets of embeddings and compare against the truth.

    Rows of both matrices follow ``truth``. Images whose ground truth is ``undefined``
    take no part.
    """
    if not len(embeddings) == len(reference) == len(truth):
        raise ValueError("embeddings, reference and truth must have one row per image")
    defined = np.array([label != UNDEFINED for label in truth], dtype=bool)
    y_true = metrics.encode([label for label in truth if label != UNDEFINED], classes)
    ours = predict(similarities(embeddings, class_matrix))[defined]
    theirs = predict(similarities(reference, class_matrix))[defined]
    n = len(classes)
    matrix = metrics.confusion_matrix(y_true, ours, n)
    reference_matrix = metrics.confusion_matrix(y_true, theirs, n)
    changed = ours != theirs
    return LabelComparison(
        label_type=label_type,
        n_scored=int(defined.sum()),
        accuracy=metrics.accuracy(matrix),
        macro_f1=metrics.macro_f1(matrix),
        reference_accuracy=metrics.accuracy(reference_matrix),
        reference_macro_f1=metrics.macro_f1(reference_matrix),
        changed=int(changed.sum()),
        changed_to_right=int((changed & (ours == y_true)).sum()),
        changed_to_wrong=int((changed & (theirs == y_true)).sum()),
    )


def worst_accuracy_drop(comparisons: Mapping[str, LabelComparison]) -> float:
    """The largest loss of accuracy over the label types, in points (0 if none lost)."""
    return max(0.0, *(-c.accuracy_change_points for c in comparisons.values()))
