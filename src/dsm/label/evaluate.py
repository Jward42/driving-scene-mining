"""Score zero-shot predictions of one label type against ground truth."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from dsm.eval import metrics
from dsm.label.prompts import UNDEFINED
from dsm.label.zeroshot import predict
from dsm.reporting import md_table


@dataclass(frozen=True)
class LabelTypeResult:
    label_type: str
    classes: tuple[str, ...]
    n_images: int
    n_undefined: int  # ground truth "undefined": excluded from every number below
    confusion: np.ndarray  # true classes in rows, predicted in columns
    accuracy: float
    accuracy_ci: tuple[float, float]
    macro_f1: float
    macro_f1_ci: tuple[float, float]
    balanced_accuracy: float
    majority_class: str
    majority_accuracy: float
    #: Class index per evaluated image, aligned across models; -1 where truth is undefined.
    truth_index: np.ndarray
    predicted_index: np.ndarray

    @property
    def n_scored(self) -> int:
        return int(self.confusion.sum())


def evaluate(
    label_type: str,
    classes: Sequence[str],
    scores: np.ndarray,
    truth: Sequence[str],
    reference_truth: Sequence[str],
    *,
    n_resamples: int = 1000,
    seed: int = 0,
) -> LabelTypeResult:
    """Score ``scores`` (``[n_images, n_classes]``, rows aligned with ``truth``).

    Images whose ground truth is ``undefined`` are dropped before scoring: the dataset gives
    no answer for them, so a prediction can be neither right nor wrong. ``reference_truth``
    are labels of the training pool; they only choose the class the majority baseline
    predicts.
    """
    if scores.shape != (len(truth), len(classes)):
        raise ValueError(f"scores have shape {scores.shape}, expected {(len(truth), len(classes))}")
    defined = np.array([label != UNDEFINED for label in truth], dtype=bool)
    y_true = metrics.encode([label for label in truth if label != UNDEFINED], classes)
    predicted_index = predict(scores)
    y_pred = predicted_index[defined]
    truth_index = np.full(len(truth), -1, dtype=np.int64)
    truth_index[defined] = y_true
    reference = metrics.encode([label for label in reference_truth if label != UNDEFINED], classes)
    n = len(classes)
    matrix = metrics.confusion_matrix(y_true, y_pred, n)
    majority, majority_accuracy = metrics.majority_baseline(y_true, reference, n)
    return LabelTypeResult(
        label_type=label_type,
        classes=tuple(classes),
        n_images=len(truth),
        n_undefined=int((~defined).sum()),
        confusion=matrix,
        accuracy=metrics.accuracy(matrix),
        accuracy_ci=metrics.bootstrap_ci(
            y_true, y_pred, n, metrics.accuracy, n_resamples=n_resamples, seed=seed
        ),
        macro_f1=metrics.macro_f1(matrix),
        macro_f1_ci=metrics.bootstrap_ci(
            y_true, y_pred, n, metrics.macro_f1, n_resamples=n_resamples, seed=seed
        ),
        balanced_accuracy=metrics.balanced_accuracy(matrix),
        majority_class=classes[majority],
        majority_accuracy=majority_accuracy,
        truth_index=truth_index,
        predicted_index=predicted_index,
    )


def _pct(value: float) -> str:
    return f"{100 * value:.2f}"


def render_result(result: LabelTypeResult) -> str:
    """Markdown for one label type: headline numbers, per-class scores, confusion matrix."""
    r = result
    scores = metrics.class_scores(r.confusion)
    out = [
        f"### `{r.label_type}`",
        "",
        f"{r.n_scored:,} images scored; {r.n_undefined:,} of {r.n_images:,} have the ground "
        "truth `undefined` and are excluded.",
        "",
        md_table(
            ["metric", "value %", "95% interval"],
            [
                (
                    "accuracy",
                    _pct(r.accuracy),
                    f"{_pct(r.accuracy_ci[0])} to {_pct(r.accuracy_ci[1])}",
                ),
                (
                    "macro F1",
                    _pct(r.macro_f1),
                    f"{_pct(r.macro_f1_ci[0])} to {_pct(r.macro_f1_ci[1])}",
                ),
                ("balanced accuracy", _pct(r.balanced_accuracy), ""),
                (
                    f"baseline: always `{r.majority_class}`",
                    _pct(r.majority_accuracy),
                    "",
                ),
            ],
        ),
        "",
        md_table(
            ["class", "support", "precision %", "recall %", "F1 %"],
            [
                (
                    name,
                    int(scores.support[i]),
                    _pct(scores.precision[i]),
                    _pct(scores.recall[i]),
                    _pct(scores.f1[i]),
                )
                for i, name in enumerate(r.classes)
            ],
        ),
        "",
        "Confusion matrix, true class in rows, predicted class in columns:",
        "",
        md_table(
            ["true \\ predicted", *r.classes],
            [(name, *(int(v) for v in r.confusion[i])) for i, name in enumerate(r.classes)],
        ),
        "",
    ]
    return "\n".join(out)
