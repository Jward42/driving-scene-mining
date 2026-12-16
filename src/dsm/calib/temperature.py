"""Temperature scaling: one number per label type that turns similarities into probabilities.

A zero-shot label comes with scores, one cosine similarity per class. To use them for
decisions ("accept this label without review"), they have to become a confidence that means
something: of the labels given with confidence 0.9, about nine in ten should be right.

The probabilities are ``softmax(scale * similarity)``. The scale an encoder was trained with
(100 for the model used here) was fitted for matching images to captions among thousands of
candidates, not for choosing among six weather classes, so the confidences it gives are not
calibrated. Temperature scaling refits that one number on labeled images by maximum
likelihood. It cannot change which class has the highest score, so accuracy stays exactly
the same; only the confidence attached to each label changes.

``scale`` is the inverse of what the literature calls the temperature: a smaller scale is a
higher temperature and gives flatter, less confident probabilities.

The method is from Guo et al., "On Calibration of Modern Neural Networks" (2017); the
expected calibration error with equal-width bins is the measure used there.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np


def log_probabilities(scores: np.ndarray, scale: float | np.ndarray) -> np.ndarray:
    """Logarithm of ``softmax(scale * similarity)`` over the classes.

    ``scale`` is one number, or one number per image. Computed from log-sum-exp and not from
    the probabilities, so that a class with a probability too small to represent keeps a
    finite logarithm.
    """
    scale = np.asarray(scale, dtype=np.float64)
    if scale.ndim > 1 or (scale.ndim == 1 and len(scale) != len(scores)):
        raise ValueError("need one scale, or one scale per image")
    if not (np.isfinite(scale) & (scale > 0)).all():
        raise ValueError("scales must be positive and finite")
    logits = scale.reshape(-1, 1) * scores.astype(np.float64)
    peak = logits.max(axis=1, keepdims=True)
    return logits - peak - np.log(np.exp(logits - peak).sum(axis=1, keepdims=True))


def nll(scores: np.ndarray, y: np.ndarray, scale: float | np.ndarray) -> float:
    """Mean negative log-likelihood of the true classes, in nats."""
    return float(-log_probabilities(scores, scale)[np.arange(len(y)), y].mean())


def nll_slope(scores: np.ndarray, y: np.ndarray, scale: float) -> float:
    """Derivative of ``nll`` with respect to the scale.

    Per image it is the score the model expects under its own probabilities minus the score
    of the true class: negative while raising the scale still helps.
    """
    probs = np.exp(log_probabilities(scores, scale))
    expected = (probs * scores).sum(axis=1)
    return float((expected - scores[np.arange(len(y)), y]).mean())


def fit_scale(
    scores: np.ndarray, y: np.ndarray, *, low: float, high: float, tol: float = 1e-6
) -> float:
    """The scale between ``low`` and ``high`` with the lowest ``nll`` on ``(scores, y)``.

    The loss is convex in the scale, so on the logarithm of the scale it still has a single
    valley, and a golden-section search finds its bottom to within ``tol`` (in log scale).
    Before searching, the slope of the loss must be negative at ``low`` and positive at
    ``high``: only then does the lowest value lie strictly inside the range. Otherwise it
    lies at an end or beyond it, or the loss is flat (all labels right, all classes equally
    scored, ...); that is an error, not an answer.
    """
    if not 0 < low < high:
        raise ValueError("need 0 < low < high")
    if not (tol > 0 and math.isfinite(tol)):
        raise ValueError("tol must be positive and finite")
    if len(y) == 0:
        raise ValueError("cannot fit a scale on no images")
    if not (nll_slope(scores, y, low) < 0 < nll_slope(scores, y, high)):
        raise ValueError(
            f"the loss has no minimum inside the search range [{low:g}, {high:g}]: its slope "
            f"is {nll_slope(scores, y, low):.3g} at the lower end and "
            f"{nll_slope(scores, y, high):.3g} at the upper end; widen the range"
        )
    ratio = (math.sqrt(5) - 1) / 2
    a, b = math.log(low), math.log(high)

    def loss(log_scale: float) -> float:
        return nll(scores, y, math.exp(log_scale))

    c, d = b - ratio * (b - a), a + ratio * (b - a)
    loss_c, loss_d = loss(c), loss(d)
    # Every step shrinks the bracket by the same factor; 200 steps shrink it by 1e-41, far
    # below what floating point resolves, so a tolerance nothing can reach ends here too.
    for _ in range(200):
        if b - a <= tol:
            break
        if loss_c < loss_d:
            b, d, loss_d = d, c, loss_c
            c = b - ratio * (b - a)
            loss_c = loss(c)
        else:
            a, c, loss_c = c, d, loss_d
            d = a + ratio * (b - a)
            loss_d = loss(d)
    return math.exp((a + b) / 2)


def top_label(probs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Predicted class and the probability given to it, per image."""
    predicted = probs.argmax(axis=1)
    return predicted, probs[np.arange(len(probs)), predicted]


@dataclass(frozen=True)
class Bin:
    low: float
    high: float
    count: int
    mean_confidence: float  # nan for an empty bin
    accuracy: float  # nan for an empty bin


def _edges(n_bins: int) -> np.ndarray:
    return np.linspace(0.0, 1.0, n_bins + 1)


def _index(confidence: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Bin of each confidence: bins are ``(low, high]`` and the first also takes 0."""
    return np.clip(np.searchsorted(edges, confidence, side="left") - 1, 0, len(edges) - 2)


def reliability(confidence: np.ndarray, correct: np.ndarray, n_bins: int) -> list[Bin]:
    """Equal-width bins of the confidence with the accuracy inside each."""
    _check(confidence, correct, n_bins)
    edges = _edges(n_bins)  # the same numbers assign the images and label the bins
    index = _index(confidence, edges)
    out = []
    for i in range(n_bins):
        members = index == i
        count = int(members.sum())
        out.append(
            Bin(
                low=float(edges[i]),
                high=float(edges[i + 1]),
                count=count,
                mean_confidence=float(confidence[members].mean()) if count else math.nan,
                accuracy=float(correct[members].mean()) if count else math.nan,
            )
        )
    return out


def ece(confidence: np.ndarray, correct: np.ndarray, n_bins: int = 15) -> float:
    """Expected calibration error with equal-width bins.

    The images are sorted into bins by confidence; in each bin the mean confidence is
    compared with the share that is correct; the absolute gaps are averaged with the bins
    weighted by how many images they hold. Zero means that, bin by bin, confidence and
    accuracy agree. It is a property of the top label only, and with most images in one or
    two bins it mostly reports on those.
    """
    _check(confidence, correct, n_bins)
    index = _index(confidence, _edges(n_bins))
    # count * |accuracy - mean confidence| of a bin is |number correct - sum of confidences|.
    hits = np.bincount(index, weights=correct.astype(np.float64), minlength=n_bins)
    mass = np.bincount(index, weights=confidence, minlength=n_bins)
    return float(np.abs(hits - mass).sum() / len(confidence))


def ece_equal_mass(confidence: np.ndarray, correct: np.ndarray, n_bins: int = 15) -> float:
    """The same gap with bins that hold about equally many images instead of equal widths.

    When confidences crowd near 1, equal-width bins leave most bins nearly empty; bins of
    about equal size spread the resolution to where the images are. Images with the same
    confidence always share a bin, so the result does not depend on the order of the
    images: each cut is placed between the two distinct confidences where the number of
    images below it comes closest to an equal share. With many ties the bins are then less
    equal in size, and there can be fewer of them. Reported next to ``ece`` as a check that
    a conclusion does not hinge on the binning.
    """
    _check(confidence, correct, n_bins)
    values, counts = np.unique(confidence, return_counts=True)
    below = np.cumsum(counts)[:-1]  # images up to and including each value but the largest
    index = np.zeros(len(confidence), dtype=np.int64)
    if len(below) and n_bins > 1:
        shares = len(confidence) * np.arange(1, n_bins) / n_bins
        nearest = np.abs(below[None, :] - shares[:, None]).argmin(axis=1)
        index = np.searchsorted(values[np.unique(nearest)], confidence, side="left")
    hits = np.bincount(index, weights=correct.astype(np.float64))
    mass = np.bincount(index, weights=confidence)
    return float(np.abs(hits - mass).sum() / len(confidence))


def _check(confidence: np.ndarray, correct: np.ndarray, n_bins: int) -> None:
    if n_bins < 1:
        raise ValueError("need at least one bin")
    if len(confidence) == 0 or len(confidence) != len(correct):
        raise ValueError("confidence and correct must be non-empty and of equal length")
    if confidence.min() < 0 or confidence.max() > 1:
        raise ValueError("confidence must lie in [0, 1]")


def brier(probs: np.ndarray, y: np.ndarray) -> float:
    """Mean squared distance between the probability vector and the one-hot truth."""
    target = np.zeros_like(probs)
    target[np.arange(len(y)), y] = 1.0
    return float(((probs - target) ** 2).sum(axis=1).mean())


def cross_fitted(
    scores: np.ndarray,
    y: np.ndarray,
    fold_of: np.ndarray,
    *,
    low: float,
    high: float,
) -> tuple[np.ndarray, list[float]]:
    """A scale for every image, fitted without it.

    ``fold_of`` assigns each image to a fold. For each fold the scale is fitted on the other
    folds and given to the images of this one. Scoring the images with these scales shows
    how a scale fitted on some images carries over to others of the same kind, which
    scoring a scale on the images it was fitted on cannot show. Returns the scale of each
    image and the scale of each fold.
    """
    folds = sorted(set(fold_of.tolist()))
    if len(folds) < 2:
        raise ValueError("need at least two folds")
    scale_of = np.empty(len(y), dtype=np.float64)
    scales = []
    for fold in folds:
        held = fold_of == fold
        scale = fit_scale(scores[~held], y[~held], low=low, high=high)
        scale_of[held] = scale
        scales.append(scale)
    return scale_of, scales


@dataclass(frozen=True)
class Summary:
    """Calibration of one set of probabilities against the truth."""

    nll: float
    brier: float
    ece: float
    ece_equal_mass: float
    mean_confidence: float
    accuracy: float


def summarise(log_probs: np.ndarray, y: np.ndarray, n_bins: int) -> Summary:
    """Measures of the probabilities given by their logarithms (see ``log_probabilities``)."""
    probs = np.exp(log_probs)
    predicted, confidence = top_label(probs)
    correct = predicted == y
    return Summary(
        nll=float(-log_probs[np.arange(len(y)), y].mean()),
        brier=brier(probs, y),
        ece=ece(confidence, correct, n_bins),
        ece_equal_mass=ece_equal_mass(confidence, correct, n_bins),
        mean_confidence=float(confidence.mean()),
        accuracy=float(correct.mean()),
    )


def resamples(n: int, n_resamples: int, seed: int) -> Iterator[np.ndarray]:
    """Row numbers of ``n_resamples`` samples of ``n`` images drawn with replacement."""
    rng = np.random.default_rng(seed)
    for _ in range(n_resamples):
        yield rng.integers(0, n, size=n)


def percentile_interval(values: np.ndarray, level: float) -> tuple[float, float]:
    if not 0 < level < 1:
        raise ValueError("level must be between 0 and 1")
    tail = (1 - level) / 2
    low, high = np.quantile(values, [tail, 1 - tail])
    return float(low), float(high)
