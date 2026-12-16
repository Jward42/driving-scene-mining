"""Acceptance thresholds on label confidence, and what they deliver.

Triage splits automatic labels in two: those confident enough to be accepted as they are,
and the rest, which a person reviews. A threshold trades two quantities against each other:

- coverage: the share of labels accepted without review;
- accuracy among the accepted labels, which is what the consumer of those labels gets.

Thresholds are chosen on labeled images to reach a target accuracy. Two choices are made
here, and both are kept visible in the results:

- one threshold for all labels of a label type, or one per predicted class. A single
  threshold treats "0.9 sure it is a tunnel" like "0.9 sure it is a city street"; the
  calibration report shows that these are not equally trustworthy.
- taking the largest accepted set whose observed accuracy reaches the target (the plain
  rule), or the largest whose accuracy is credibly above it (the guarded rule: the lower
  end of a Wilson interval must reach the target). The plain rule picks a set that just
  meets the target on the images it was chosen on, so nothing keeps it above the target on
  other images, and a set of ten labels that are all right says little about a 99% target.
  How often each rule held on a second set of images is what the report measures.

Selective classification with a guaranteed risk is treated rigorously by Geifman and
El-Yaniv (2017); the guarded rule here is a simpler relative and guarantees nothing: the
bound is checked at every threshold and the largest passing set is taken, which the
nominal level of the bound does not account for.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np


def wilson_interval(
    successes: np.ndarray | int, n: np.ndarray | int, z: float
) -> tuple[np.ndarray, np.ndarray]:
    """Wilson score interval for a share of ``successes`` out of ``n``, at ``z`` standard errors.

    Unlike "share plus or minus z standard errors" it stays inside [0, 1] and does not
    collapse to a point when every trial is a success. With no trials it is the whole range.
    """
    s = np.asarray(successes, dtype=np.float64)
    count = np.asarray(n, dtype=np.float64)
    if (s < 0).any() or (s > count).any():
        raise ValueError("need 0 <= successes <= n")
    safe = np.where(count > 0, count, 1.0)
    share = s / safe
    denom = 1 + z * z / safe
    centre = (share + z * z / (2 * safe)) / denom
    half = z * np.sqrt(share * (1 - share) / safe + z * z / (4 * safe * safe)) / denom
    low = np.where(count > 0, np.clip(centre - half, 0.0, 1.0), 0.0)
    high = np.where(count > 0, np.clip(centre + half, 0.0, 1.0), 1.0)
    return low, high


def z_one_sided(level: float) -> float:
    """Standard errors that leave ``1 - level`` in one tail of a normal distribution."""
    if not 0.5 < level < 1:
        raise ValueError("level must be between 0.5 and 1")
    return NormalDist().inv_cdf(level)


def z_two_sided(level: float) -> float:
    """Standard errors that leave ``1 - level`` in both tails together."""
    if not 0 < level < 1:
        raise ValueError("level must be between 0 and 1")
    return NormalDist().inv_cdf(1 - (1 - level) / 2)


@dataclass(frozen=True)
class Curve:
    """What every possible threshold accepts: entry ``i`` is ``confidence >= thresholds[i]``."""

    thresholds: np.ndarray  # the distinct confidences, highest first
    accepted: np.ndarray  # number of labels at or above the threshold
    correct: np.ndarray  # of those, the number that are right


def acceptance_curve(confidence: np.ndarray, correct: np.ndarray) -> Curve:
    """Accepted and correct counts for every distinct confidence used as a threshold.

    Labels with the same confidence are accepted or reviewed together, so there is one entry
    per distinct value, not one per label.
    """
    if len(confidence) != len(correct):
        raise ValueError("confidence and correct differ in length")
    order = np.argsort(-confidence, kind="stable")
    ranked = confidence[order]
    hits = np.cumsum(correct[order])
    last = (
        np.nonzero(np.r_[ranked[1:] != ranked[:-1], True])[0] if len(ranked) else np.array([], int)
    )
    return Curve(thresholds=ranked[last], accepted=last + 1, correct=hits[last])


def choose_threshold(curve: Curve, target: float, guard_z: float | None = None) -> float:
    """The lowest threshold whose accepted labels reach ``target``; infinity if none does.

    Without ``guard_z`` the observed accuracy of the accepted labels must reach the target.
    With it, the lower end of their Wilson interval at ``guard_z`` standard errors must.
    Accuracy is not monotone in the threshold, so the lowest passing threshold is looked for
    among all of them: it accepts the most.
    """
    if not 0 < target <= 1:
        raise ValueError("target must be in (0, 1]")
    if len(curve.thresholds) == 0:
        return math.inf
    if guard_z is None:
        value = curve.correct / curve.accepted
    else:
        value, _ = wilson_interval(curve.correct, curve.accepted, guard_z)
    passing = np.nonzero(value >= target)[0]
    return math.inf if len(passing) == 0 else float(curve.thresholds[passing[-1]])


@dataclass(frozen=True)
class Policy:
    """Thresholds for one label type: a label is accepted if its confidence reaches the
    threshold of its predicted class. Infinity means no label of that class is accepted."""

    target: float
    per_class: bool
    guarded: bool
    thresholds: tuple[float, ...]  # one per class; all equal when ``per_class`` is false

    def accepts(self, confidence: np.ndarray, predicted: np.ndarray) -> np.ndarray:
        return confidence >= np.asarray(self.thresholds)[predicted]


def fit_policy(
    confidence: np.ndarray,
    predicted: np.ndarray,
    correct: np.ndarray,
    n_classes: int,
    *,
    target: float,
    per_class: bool,
    guard_z: float | None,
) -> Policy:
    """Choose thresholds on labeled images.

    With ``per_class`` every predicted class gets its own threshold and has to reach the
    target on its own labels. On the labels the thresholds were chosen on, the accepted
    labels as a whole then reach it too, if any are accepted: their accuracy is the mean
    of the accepting classes' accuracies, weighted by how many labels each accepts. No
    class is carried by another. On other labels neither a class nor the whole is bound
    to reach the target.
    """
    if per_class:
        thresholds = tuple(
            choose_threshold(
                acceptance_curve(confidence[predicted == k], correct[predicted == k]),
                target,
                guard_z,
            )
            for k in range(n_classes)
        )
    else:
        single = choose_threshold(acceptance_curve(confidence, correct), target, guard_z)
        thresholds = (single,) * n_classes
    return Policy(
        target=target, per_class=per_class, guarded=guard_z is not None, thresholds=thresholds
    )


@dataclass(frozen=True)
class Outcome:
    """What a set of accepted labels amounts to on labeled images."""

    n: int  # labels offered
    accepted: int
    correct: int  # of the accepted
    interval: tuple[float, float]  # Wilson interval of the accuracy among the accepted

    @property
    def coverage(self) -> float:
        return self.accepted / self.n if self.n else math.nan

    @property
    def accuracy(self) -> float:
        return self.correct / self.accepted if self.accepted else math.nan


def outcome(accepted: np.ndarray, correct: np.ndarray, z: float) -> Outcome:
    n_accepted = int(accepted.sum())
    n_correct = int((accepted & correct).sum())
    low, high = wilson_interval(n_correct, n_accepted, z)
    return Outcome(
        n=len(accepted), accepted=n_accepted, correct=n_correct, interval=(float(low), float(high))
    )


def outcomes_by_class(
    accepted: np.ndarray, predicted: np.ndarray, correct: np.ndarray, n_classes: int, z: float
) -> tuple[Outcome, ...]:
    """The outcome among the labels of each predicted class."""
    return tuple(
        outcome(accepted[predicted == k], correct[predicted == k], z) for k in range(n_classes)
    )
