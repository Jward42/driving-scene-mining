"""Fit one scale per label type and measure the confidences before and after.

Three questions are kept apart, because they have different answers:

- How well calibrated are the confidences with the encoder's own scale? (``native``)
- How well can one scale do on the images it was fitted on? (``in_sample``: a lower bound
  on the error, not an estimate of what to expect elsewhere)
- What is to be expected on images the scale has not seen? (``cross_fitted`` inside the
  fitting role, and ``fitted`` on a second role that took no part in the fit)
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import StratifiedKFold

from dsm.calib import temperature
from dsm.calib.temperature import Bin, Summary
from dsm.label.zeroshot import predict

NATIVE = "native"
IN_SAMPLE = "in_sample"
CROSS_FITTED = "cross_fitted"
FITTED = "fitted"


@dataclass(frozen=True)
class Settings:
    native_scale: float  # the scale the encoder was trained with
    low: float  # search range of the fitted scale
    high: float
    bins: int = 15
    folds: int = 5
    seed: int = 0
    resamples: int = 1000
    level: float = 0.95

    def __post_init__(self) -> None:
        if not 0 < self.low < self.native_scale < self.high:
            raise ValueError("need 0 < low < native_scale < high")
        if self.bins < 2 or self.folds < 2 or self.resamples < 1:
            raise ValueError("need at least two bins, two folds and one resample")
        if not 0 < self.level < 1:
            raise ValueError("level must be between 0 and 1")


@dataclass(frozen=True)
class PredictedClass:
    """The images given one label: how sure the labels were and how many were right."""

    name: str
    count: int
    mean_confidence: float  # nan if the class was never predicted
    precision: float  # nan if the class was never predicted


@dataclass(frozen=True)
class Variant:
    scales: tuple[float, ...]  # one scale, or one per fold
    summary: Summary
    ece_interval: tuple[float, float]
    #: ECE of this variant minus that of the first variant on the same images, with an
    #: interval from the same resamples. None for the first variant itself.
    ece_change: tuple[float, float, float] | None
    bins: tuple[Bin, ...]
    by_predicted: tuple[PredictedClass, ...]


@dataclass(frozen=True)
class RoleResult:
    n: int
    variants: dict[str, Variant]


@dataclass(frozen=True)
class Calibration:
    scale: float  # fitted on every image of the fitting role; the one to use from here on
    fit: RoleResult
    held_out: RoleResult | None


def stratified_folds(y: np.ndarray, n_folds: int, seed: int) -> np.ndarray:
    """A fold number per image, with every class spread evenly over the folds."""
    counts = np.bincount(y)
    if counts[counts > 0].min() < n_folds:
        raise ValueError(f"a class has fewer than {n_folds} images; use fewer folds")
    fold_of = np.empty(len(y), dtype=np.int64)
    splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for fold, (_, held) in enumerate(splitter.split(np.zeros((len(y), 1)), y)):
        fold_of[held] = fold
    return fold_of


def _by_predicted(
    predicted: np.ndarray, confidence: np.ndarray, correct: np.ndarray, classes: Sequence[str]
) -> tuple[PredictedClass, ...]:
    out = []
    for index, name in enumerate(classes):
        members = predicted == index
        count = int(members.sum())
        out.append(
            PredictedClass(
                name=name,
                count=count,
                mean_confidence=float(confidence[members].mean()) if count else math.nan,
                precision=float(correct[members].mean()) if count else math.nan,
            )
        )
    return tuple(out)


def measure(
    scores: np.ndarray,
    y: np.ndarray,
    classes: Sequence[str],
    candidates: Mapping[str, float | np.ndarray],
    settings: Settings,
    fitted_scales: Mapping[str, Sequence[float]] | None = None,
) -> RoleResult:
    """Score the same images under several scales against the same truth.

    ``candidates`` maps a name to one scale, or to one scale per image; the first one is the
    baseline the others are compared with. A candidate with one scale per image needs an
    entry in ``fitted_scales``: the scales that were fitted, in the order they were fitted,
    which is what the result records for it. A positive scale cannot change which class
    scores highest, and this is checked for every candidate rather than assumed: rescaling
    may change how sure a label is, never which label it is.
    """
    predicted = predict(scores)
    correct = predicted == y
    log_probs = {
        name: temperature.log_probabilities(scores, scale) for name, scale in candidates.items()
    }
    confidences = {}
    for name, logs in log_probs.items():
        top, confidence = temperature.top_label(np.exp(logs))
        if not np.array_equal(top, predicted):
            raise RuntimeError(f"{name} probabilities change which class is predicted")
        confidences[name] = confidence
    values = {name: np.empty(settings.resamples) for name in candidates}
    for b, rows in enumerate(temperature.resamples(len(y), settings.resamples, settings.seed)):
        # One draw of images for all candidates: their difference is a paired one.
        for name, confidence in confidences.items():
            values[name][b] = temperature.ece(confidence[rows], correct[rows], settings.bins)
    baseline = next(iter(candidates))
    variants: dict[str, Variant] = {}
    for name, scale in candidates.items():
        if fitted_scales is not None and name in fitted_scales:
            scales = tuple(float(value) for value in fitted_scales[name])
        elif np.ndim(scale) == 0:
            scales = (float(scale),)
        else:
            raise ValueError(f"{name} has one scale per image; say which scales were fitted")
        summary = temperature.summarise(log_probs[name], y, settings.bins)
        change = None
        if name != baseline:
            low, high = temperature.percentile_interval(
                values[name] - values[baseline], settings.level
            )
            change = (summary.ece - variants[baseline].summary.ece, low, high)
        variants[name] = Variant(
            scales=scales,
            summary=summary,
            ece_interval=temperature.percentile_interval(values[name], settings.level),
            ece_change=change,
            bins=tuple(temperature.reliability(confidences[name], correct, settings.bins)),
            by_predicted=_by_predicted(predicted, confidences[name], correct, classes),
        )
    return RoleResult(n=len(y), variants=variants)


def calibrate(
    scores: np.ndarray,
    y: np.ndarray,
    classes: Sequence[str],
    settings: Settings,
    held_out: tuple[np.ndarray, np.ndarray] | None = None,
) -> Calibration:
    """Fit the scale on ``(scores, y)`` and measure it there and on ``held_out``.

    ``held_out`` is a second set of scores and labels that takes no part in the fit. The
    interval of each error comes from resampling the scored images with the scales held
    fixed, so it covers the choice of evaluation images and not the uncertainty of the
    fitted scale itself; the spread of the per-fold scales is a check on how much the scale
    depends on the images it was fitted on.
    """
    scale = temperature.fit_scale(scores, y, low=settings.low, high=settings.high)
    fold_of = stratified_folds(y, settings.folds, settings.seed)
    scale_of, fold_scales = temperature.cross_fitted(
        scores, y, fold_of, low=settings.low, high=settings.high
    )
    native = settings.native_scale
    fit = measure(
        scores,
        y,
        classes,
        {NATIVE: native, IN_SAMPLE: scale, CROSS_FITTED: scale_of},
        settings,
        fitted_scales={CROSS_FITTED: fold_scales},
    )
    other = None
    if held_out is not None:
        other = measure(*held_out, classes, {NATIVE: native, FITTED: scale}, settings)
    return Calibration(scale=scale, fit=fit, held_out=other)
