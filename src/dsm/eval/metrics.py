"""Classification metrics, written out so every number in a report has a visible definition.

Conventions used everywhere in this module:

- ``classes`` fixes the order of rows and columns; labels outside it are an error.
- The confusion matrix has true classes in rows and predicted classes in columns.
- A ratio with a zero denominator is reported as 0.0 (a class that was never predicted has
  precision 0, not "undefined"), which is also scikit-learn's ``zero_division=0``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np


def encode(labels: Sequence[str], classes: Sequence[str]) -> np.ndarray:
    """Map labels to their index in ``classes``; unknown labels are an error."""
    index = {name: i for i, name in enumerate(classes)}
    if len(index) != len(classes):
        raise ValueError("duplicate class names")
    unknown = sorted({label for label in labels if label not in index})
    if unknown:
        raise ValueError(f"labels outside the class list: {unknown[:5]}")
    return np.fromiter((index[label] for label in labels), dtype=np.int64, count=len(labels))


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    """Counts with true classes in rows and predicted classes in columns."""
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred differ in length")
    flat = y_true * n_classes + y_pred
    return np.bincount(flat, minlength=n_classes * n_classes).reshape(n_classes, n_classes)


def _ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    out = np.zeros_like(numerator, dtype=np.float64)
    np.divide(numerator, denominator, out=out, where=denominator > 0)
    return out


@dataclass(frozen=True)
class ClassScores:
    precision: np.ndarray
    recall: np.ndarray
    f1: np.ndarray
    support: np.ndarray  # number of true examples per class


def class_scores(matrix: np.ndarray) -> ClassScores:
    """Per-class precision, recall and F1 from a confusion matrix."""
    true_positive = np.diag(matrix).astype(np.float64)
    predicted = matrix.sum(axis=0).astype(np.float64)
    actual = matrix.sum(axis=1).astype(np.float64)
    precision = _ratio(true_positive, predicted)
    recall = _ratio(true_positive, actual)
    f1 = _ratio(2 * precision * recall, precision + recall)
    return ClassScores(precision, recall, f1, matrix.sum(axis=1))


def accuracy(matrix: np.ndarray) -> float:
    total = matrix.sum()
    return float(np.trace(matrix) / total) if total else 0.0


def macro_f1(matrix: np.ndarray) -> float:
    """Unweighted mean of per-class F1 over the classes that occur in the ground truth.

    A class with no true example has no recall to speak of; averaging its F1 of 0 in would
    punish the model for the composition of the evaluation set.
    """
    scores = class_scores(matrix)
    present = scores.support > 0
    return float(scores.f1[present].mean()) if present.any() else 0.0


def balanced_accuracy(matrix: np.ndarray) -> float:
    """Unweighted mean of per-class recall over the classes that occur in the ground truth."""
    scores = class_scores(matrix)
    present = scores.support > 0
    return float(scores.recall[present].mean()) if present.any() else 0.0


def majority_baseline(
    y_true: np.ndarray, reference: np.ndarray, n_classes: int
) -> tuple[int, float]:
    """Accuracy on ``y_true`` of always predicting the most frequent class of ``reference``.

    ``reference`` should be labels the model developer is allowed to look at (the training
    pool), so that the baseline does not peek at the evaluation labels either. Ties go to
    the lower class index.
    """
    majority = int(np.bincount(reference, minlength=n_classes).argmax())
    return majority, float((y_true == majority).mean()) if y_true.size else 0.0


Metric = Callable[[np.ndarray], float]


def bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_classes: int,
    metric: Metric,
    *,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap interval for ``metric`` of the confusion matrix.

    Images are resampled with replacement, the metric is recomputed on each resample, and
    the interval is cut from the resulting distribution. It reflects only the uncertainty
    from having a finite evaluation set drawn from the same population; it says nothing
    about data from elsewhere.
    """
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    n = y_true.size
    if n == 0:
        raise ValueError("cannot bootstrap an empty evaluation set")
    rng = np.random.default_rng(seed)
    pair = y_true * n_classes + y_pred
    values = np.empty(n_resamples)
    for b in range(n_resamples):
        sample = pair[rng.integers(0, n, size=n)]
        matrix = np.bincount(sample, minlength=n_classes * n_classes).reshape(n_classes, n_classes)
        values[b] = metric(matrix)
    tail = (1 - confidence) / 2
    low, high = np.quantile(values, [tail, 1 - tail])
    return float(low), float(high)
