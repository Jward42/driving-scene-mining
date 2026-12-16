"""Markdown report and metrics record of a triage run."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from dsm.reporting import md_table
from dsm.triage.evaluate import RULES, ScaleEffect, Settings, Triage
from dsm.triage.policy import Outcome

RULE_NAMES = {
    "single": "one threshold, plain",
    "single_guarded": "one threshold, guarded",
    "per_class": "per class, plain",
    "per_class_guarded": "per class, guarded",
}


def _pct(value: float) -> str:
    return "n/a" if math.isnan(value) else f"{100 * value:.2f}"


def _accuracy(result: Outcome) -> str:
    if result.accepted == 0:
        return "n/a"
    low, high = result.interval
    return f"{_pct(result.accuracy)} ({_pct(low)} to {_pct(high)})"


def verdict(result: Outcome, target: float) -> str:
    """How the accuracy of the accepted labels stands against the target."""
    if result.accepted == 0:
        return "nothing accepted"
    low, high = result.interval
    if low >= target:
        return "above"
    if high < target:
        return "below"
    return "reached, not shown" if result.accuracy >= target else "missed, not shown"


def _threshold(value: float) -> str:
    return "none" if math.isinf(value) else f"{value:.3f}"


def _overview_rows(results: Mapping[str, Triage]) -> list[list[object]]:
    rows = []
    for name in RULES:
        cells = [
            (target, rule.check)
            for triage in results.values()
            for (target, rule_name), rule in triage.results.items()
            if rule_name == name and rule.check is not None
        ]
        accepting = [(target, check) for target, check in cells if check.accepted]
        verdicts = [verdict(check, target) for target, check in accepting]
        rows.append(
            [
                RULE_NAMES[name],
                len(cells),
                len(accepting),
                sum(check.accuracy >= target for target, check in accepting),
                verdicts.count("above"),
                verdicts.count("below"),
            ]
        )
    return rows


def render(
    results: Mapping[str, Triage],
    settings: Settings,
    *,
    model_id: str,
    prompt_version: str,
    scales: Mapping[str, float],
    fit_role: str,
    check_role: str,
    n_undefined: Mapping[str, tuple[int, int]],
    native_scale: float,
    scale_effects: Mapping[str, Mapping[tuple[float, str], ScaleEffect]],
    figure: str | None = None,
    figure_min_accepted: int = 0,
    tuned_role: str | None = None,
    notes: Sequence[str] = (),
) -> str:
    """``tuned_role`` is the role encoder, prompts and scale were chosen on, if it is one of
    the two: what a check on it shows is then something else."""
    level = f"{100 * settings.interval_level:g}%"
    guard = f"{100 * settings.guard_level:g}%"
    targets = ", ".join(f"{100 * t:g}%" for t in settings.targets)
    lines = [
        "# Triage of the zero-shot labels by confidence",
        "",
        f"Encoder `{model_id}`, prompt set `{prompt_version}`. A label whose confidence reaches a "
        "threshold is accepted as it is; the others would go to a person. Two numbers describe "
        "a threshold: **coverage**, the share of labels accepted, and the **accuracy of the "
        "accepted labels**. Both are counted over the images with a defined ground truth. "
        "The confidence is the largest "
        "value of `softmax(scale * cosine similarity)` with the scale fitted in the "
        "calibration step (" + ", ".join(f"{t} {scale:.2f}" for t, scale in scales.items()) + ").",
        "",
        f"Thresholds were chosen on the `{fit_role}` role for target accuracies of {targets} "
        f"and then applied, unchanged, to the `{check_role}` role. Four rules are compared:",
        "",
        "- *one threshold* for all labels of a label type, or one *per class*: a label is then "
        "accepted if its confidence reaches the threshold of the class it names, and each "
        "class has to reach the target on its own labels.",
        "- *plain*: the lowest threshold at which the accepted labels of "
        f"`{fit_role}` are right at least as often as the target asks. *guarded*: the lowest "
        f"threshold at which the lower end of a one-sided {guard} Wilson interval of that "
        "accuracy reaches the target, so that a handful of right labels is not taken as "
        "proof of a high accuracy.",
        "",
        "Images whose ground truth is `undefined` are left out: "
        + "; ".join(
            f"{t}: {a:,} of `{fit_role}`, {b:,} of `{check_role}`"
            for t, (a, b) in n_undefined.items()
        )
        + ". In use they would be labeled and accepted or reviewed like any other image.",
        "",
        "## Did the thresholds chosen on one role hold on the other?",
        "",
        f"One row per rule, over the {len(results)} label types and {len(settings.targets)} "
        f'targets. "Above" and "below" mean that the whole {level} Wilson interval of the '
        f"accuracy on `{check_role}` lies at or above, or below, the target. These are counts "
        "of what happened in this run, over pairs that share images and label types; they are "
        "not an estimate of how often a rule would hold elsewhere.",
        "",
        md_table(
            [
                "rule",
                "label type and target pairs",
                "accepting any label",
                f"accuracy on {check_role} at or above target",
                "interval above target",
                "interval below target",
            ],
            _overview_rows(results),
        ),
        "",
        "## Coverage and accuracy by rule",
        "",
        f"Coverage and accuracy in percent; the interval is a {level} Wilson interval of the "
        f'accuracy among the accepted labels of `{check_role}`. "reached, not shown" means '
        'the accuracy is at or above the target but the interval reaches below it; "missed, '
        'not shown" the reverse.',
        "",
    ]
    headers = [
        "target %",
        "rule",
        f"{fit_role} coverage",
        f"{fit_role} accuracy",
        f"{check_role} coverage",
        f"{check_role} accuracy ({level} interval)",
        "against target",
    ]
    for label_type, triage in results.items():
        assert triage.accept_all_check is not None
        rows: list[list[object]] = []
        for (target, name), rule in triage.results.items():
            assert rule.check is not None
            rows.append(
                [
                    f"{100 * target:g}",
                    RULE_NAMES[name],
                    _pct(rule.fit.coverage),
                    _pct(rule.fit.accuracy),
                    _pct(rule.check.coverage),
                    _accuracy(rule.check),
                    verdict(rule.check, target),
                ]
            )
        lines += [
            f"### {label_type}",
            "",
            f"Accepting every label: accuracy {_pct(triage.accept_all_fit.accuracy)}% on "
            f"`{fit_role}` ({triage.accept_all_fit.n:,} labels) and "
            f"{_pct(triage.accept_all_check.accuracy)}% on `{check_role}` "
            f"({triage.accept_all_check.n:,} labels).",
            "",
            md_table(headers, rows),
            "",
        ]
    if figure is not None:
        lines += [
            f"![Accuracy of the accepted labels against coverage]({figure})",
            "",
            "The lines sweep one threshold from strict (left) to accepting everything (right), "
            f"once on `{fit_role}` and once on `{check_role}`; they start where "
            f"{figure_min_accepted} labels are accepted, because the accuracy of fewer labels "
            f"jumps with every one of them. The markers are the per-class guarded rule on "
            f"`{check_role}`, one per target. Dashed lines mark the targets.",
            "",
        ]
    lines += [
        "## Per-class thresholds of the guarded rule",
        "",
        f'Threshold chosen on `{fit_role}` ("none": no label of this class is accepted), and '
        f"what it accepts on `{check_role}`: number of labels and their accuracy in percent.",
        "",
    ]
    for label_type, triage in results.items():
        class_headers = ["predicted class", f"{check_role} labels"]
        for target in settings.targets:
            mark = f"{100 * target:g}%"
            class_headers += [f"threshold for {mark}", "accepted", "accuracy"]
        rows = []
        for k, name in enumerate(triage.classes):
            row: list[object] = [name]
            for i, target in enumerate(settings.targets):
                rule = triage.results[(target, "per_class_guarded")]
                assert rule.check_by_class is not None
                by_class = rule.check_by_class[k]
                if i == 0:
                    row.append(by_class.n)
                row += [
                    _threshold(rule.policy.thresholds[k]),
                    by_class.accepted,
                    _pct(by_class.accuracy),
                ]
            rows.append(row)
        lines += [f"### {label_type}", "", md_table(class_headers, rows), ""]
    effect_rows: list[list[object]] = []
    for label_type, triage in results.items():
        for (target, name), rule in triage.results.items():
            effect = scale_effects[label_type][(target, name)]
            assert rule.check is not None
            if rule.check.accepted == 0 and effect.check.accepted == 0:
                continue
            effect_rows.append(
                [
                    label_type,
                    f"{100 * target:g}",
                    RULE_NAMES[name],
                    _pct(rule.check.coverage),
                    _pct(effect.check.coverage),
                    _pct(rule.check.accuracy),
                    _pct(effect.check.accuracy),
                    effect.decided_differently,
                    _pct(effect.decided_differently / rule.check.n),
                ]
            )
    lines += [
        "## Does the fitted scale change what is accepted?",
        "",
        "A scale cannot change which class a label names. With more than two classes it can "
        "change which of two labels is the more confident one, because the confidence depends "
        "on all the scores of an image and not only on the gap between the best two. So "
        "thresholds chosen with another scale need not accept the same labels. The table "
        f"repeats every rule with the encoder's own scale ({native_scale:g}): thresholds chosen "
        f'on `{fit_role}`, applied to `{check_role}`. "Decided differently" counts the '
        f"`{check_role}` labels accepted with one scale and not with the other. Rows in which "
        "neither scale accepts anything are left out.",
        "",
        md_table(
            [
                "label type",
                "target %",
                "rule",
                "coverage, fitted scale",
                "coverage, encoder's scale",
                "accuracy, fitted scale",
                "accuracy, encoder's scale",
                "labels decided differently",
                "% of labels",
            ],
            effect_rows,
        ),
        "",
    ]
    lines += [
        "## What these numbers are and are not",
        "",
        "- The test role took no part. The thresholds recorded next to this report are among "
        "those the one final evaluation planned on it applies, unchanged.",
        (
            f"- The `{check_role}` labels chose the encoder, the prompts and the scale, and "
            "the thresholds of the other triage record were chosen on them. They did not "
            "choose the thresholds here, so the check is one of these thresholds on images "
            "they were not fitted to, with a model that was tuned on those images. Both roles "
            "come from the same dataset."
            if check_role == tuned_role
            else f"- The `{check_role}` labels were not used to choose encoder, prompts, scale "
            "or thresholds, but both roles come from the same dataset. A threshold that holds "
            f"on `{check_role}` has held on more images of the same kind, not on other "
            "cameras, places or seasons."
        ),
        "- The scale was fitted to make the confidences better estimates of the probability "
        "of being right. Whether it also changes which labels are accepted is measured in "
        "the section above, for this run only.",
        "- The guarded rule is a caution, not a guarantee: the bound is evaluated at every "
        "possible threshold and the largest passing set is taken, which a single interval "
        "does not account for, and the labels of the two roles share whatever is systematic "
        "in the dataset.",
        "- An accuracy is counted against the dataset's own labels. Where those are wrong or "
        "debatable (`partly cloudy` against `clear`, say), an accepted label that disagrees "
        "counts as an error and one that agrees as right.",
        "- Coverage is the share of labels accepted among images with a defined ground "
        "truth, per label type. It is not yet a statement about review work or cost: images "
        "without a defined truth would be labeled too, and cost depends on how long a review "
        "takes and on what an accepted wrong label costs later.",
        *(f"- {note}" for note in notes),
        "",
    ]
    return "\n".join(lines)


def outcome_record(result: Outcome | None) -> dict[str, object] | None:
    if result is None:
        return None
    return {
        "n": result.n,
        "accepted": result.accepted,
        "correct": result.correct,
        "interval": list(result.interval),
    }


def summarise(
    results: Mapping[str, Triage],
    settings: Settings,
    scales: Mapping[str, float],
    *,
    model_id: str,
    prompt_version: str,
    native_scale: float,
    scale_effects: Mapping[str, Mapping[tuple[float, str], ScaleEffect]],
    fit_role: str,
    check_role: str,
) -> dict[str, object]:
    """The record the final evaluation reads the thresholds from. ``null`` is "accept none".

    A threshold is a value of the confidence under one scale, for the scores of one encoder
    and prompt set; the record names all three. ``encoder_scale`` holds what the same rule
    did with the encoder's own scale, for comparison only.
    """
    out: dict[str, object] = {
        "encoder": model_id,
        "prompts": prompt_version,
        # The role the thresholds were chosen on, and the one they were then applied to.
        "fit_role": fit_role,
        "check_role": check_role,
        "native_scale": native_scale,
        "settings": {
            "targets": list(settings.targets),
            "guard_level": settings.guard_level,
            "interval_level": settings.interval_level,
        },
        "scales": dict(scales),
    }
    for label_type, triage in results.items():
        rules = []
        for (target, name), rule in triage.results.items():
            effect = scale_effects[label_type][(target, name)]
            rules.append(
                {
                    "target": target,
                    "rule": name,
                    "thresholds": {
                        class_name: None if math.isinf(value) else value
                        for class_name, value in zip(
                            triage.classes, rule.policy.thresholds, strict=True
                        )
                    },
                    "fit": outcome_record(rule.fit),
                    "check": outcome_record(rule.check),
                    "encoder_scale": {
                        "check": outcome_record(effect.check),
                        "decided_differently": effect.decided_differently,
                    },
                }
            )
        out[label_type] = {
            "accept_all_fit": outcome_record(triage.accept_all_fit),
            "accept_all_check": outcome_record(triage.accept_all_check),
            "rules": rules,
        }
    return out
