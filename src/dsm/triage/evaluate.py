"""Choose thresholds on one role with every rule and target, and see what they deliver."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from dsm.triage import policy
from dsm.triage.policy import Curve, Outcome, Policy

#: Rule name -> (one threshold per predicted class?, guarded by a lower confidence bound?)
RULES = {
    "single": (False, False),
    "single_guarded": (False, True),
    "per_class": (True, False),
    "per_class_guarded": (True, True),
}


@dataclass(frozen=True)
class Settings:
    targets: tuple[float, ...]  # accuracy the accepted labels should have
    guard_level: float = 0.95  # one-sided level of the lower bound of the guarded rules
    interval_level: float = 0.95  # two-sided level of the reported intervals

    def __post_init__(self) -> None:
        if not self.targets or list(self.targets) != sorted(set(self.targets)):
            raise ValueError("targets must be distinct and ascending")
        if not all(0 < target < 1 for target in self.targets):
            raise ValueError("targets must lie strictly between 0 and 1")
        policy.z_one_sided(self.guard_level)
        policy.z_two_sided(self.interval_level)


@dataclass(frozen=True)
class Labels:
    """The automatic labels of one role for one label type, with whether each is right."""

    confidence: np.ndarray
    predicted: np.ndarray
    correct: np.ndarray

    def __post_init__(self) -> None:
        if not len(self.confidence) == len(self.predicted) == len(self.correct):
            raise ValueError("confidence, predicted and correct differ in length")


@dataclass(frozen=True)
class RuleResult:
    policy: Policy
    fit: Outcome  # on the labels the thresholds were chosen on
    fit_by_class: tuple[Outcome, ...]
    check: Outcome | None  # on labels that took no part in choosing them
    check_by_class: tuple[Outcome, ...] | None


@dataclass(frozen=True)
class Triage:
    classes: tuple[str, ...]
    accept_all_fit: Outcome
    accept_all_check: Outcome | None
    results: dict[tuple[float, str], RuleResult]  # (target, rule name)
    fit_curve: Curve
    check_curve: Curve | None


def measure(
    rule: Policy, labels: Labels, n_classes: int, z: float
) -> tuple[Outcome, tuple[Outcome, ...]]:
    accepted = rule.accepts(labels.confidence, labels.predicted)
    return (
        policy.outcome(accepted, labels.correct, z),
        policy.outcomes_by_class(accepted, labels.predicted, labels.correct, n_classes, z),
    )


def run(
    fit: Labels,
    classes: tuple[str, ...],
    settings: Settings,
    check: Labels | None = None,
    *,
    fit_mask: np.ndarray | None = None,
) -> Triage:
    """Fit every rule at every target on ``fit`` and measure it there and on ``check``."""
    # Report on the full official roles, but withhold duplicates from threshold selection.
    sample = (
        fit
        if fit_mask is None
        else Labels(fit.confidence[fit_mask], fit.predicted[fit_mask], fit.correct[fit_mask])
    )
    guard_z = policy.z_one_sided(settings.guard_level)
    z = policy.z_two_sided(settings.interval_level)
    n_classes = len(classes)
    results = {}
    for target in settings.targets:
        for name, (per_class, guarded) in RULES.items():
            rule = policy.fit_policy(
                sample.confidence,
                sample.predicted,
                sample.correct,
                n_classes,
                target=target,
                per_class=per_class,
                guard_z=guard_z if guarded else None,
            )
            on_fit, on_fit_by_class = measure(rule, fit, n_classes, z)
            on_check, on_check_by_class = (
                (None, None) if check is None else measure(rule, check, n_classes, z)
            )
            results[(target, name)] = RuleResult(
                rule, on_fit, on_fit_by_class, on_check, on_check_by_class
            )
    everything = np.ones(len(fit.correct), dtype=bool)
    return Triage(
        classes=classes,
        accept_all_fit=policy.outcome(everything, fit.correct, z),
        accept_all_check=None
        if check is None
        else policy.outcome(np.ones(len(check.correct), dtype=bool), check.correct, z),
        results=results,
        fit_curve=policy.acceptance_curve(fit.confidence, fit.correct),
        check_curve=None
        if check is None
        else policy.acceptance_curve(check.confidence, check.correct),
    )


@dataclass(frozen=True)
class ScaleEffect:
    """One rule at one target with thresholds chosen and applied under another scale."""

    check: Outcome
    #: Labels of the check role that are accepted under one scale and not under the other.
    decided_differently: int


def compare_scales(
    result: Triage,
    check: Labels,
    fit_other: Labels,
    check_other: Labels,
    settings: Settings,
    *,
    fit_mask: np.ndarray | None = None,
) -> dict[tuple[float, str], ScaleEffect]:
    """Repeat every rule of ``result`` with the confidences of another scale.

    ``check`` holds the confidences ``result`` was measured with; ``fit_other`` and
    ``check_other`` are the same labels with confidences under the other scale. A scale does
    not change which class is predicted, but with more than two classes it can change which
    of two labels is the more confident one, and so which labels pass a threshold. This
    counts how many do.
    """
    if not np.array_equal(check.predicted, check_other.predicted):
        raise ValueError("the two scales must leave the predicted classes as they are")
    other = run(fit_other, result.classes, settings, check=check_other, fit_mask=fit_mask)
    effects = {}
    for key, rule in result.results.items():
        other_rule = other.results[key]
        assert other_rule.check is not None
        first = rule.policy.accepts(check.confidence, check.predicted)
        second = other_rule.policy.accepts(check_other.confidence, check_other.predicted)
        effects[key] = ScaleEffect(
            check=other_rule.check, decided_differently=int((first != second).sum())
        )
    return effects
