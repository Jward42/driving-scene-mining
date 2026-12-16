"""How far two reviewers of the same items agree.

Two numbers per question: the share of items on which both gave the same answer, and
Cohen's kappa, which sets that share against the agreement two reviewers would reach by
chance if each kept their own mix of answers. A model that is to stand in for a person on
items the person did not review has to be measured this way on items both reviewed.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from dsm.reporting import md_table
from dsm.review.protocol import DATASET_ONLY, MODEL_ONLY, OUTCOMES, Protocol
from dsm.review.report import OUTCOME_NAMES
from dsm.review.tally import Judged

Pair = tuple[str, str]  # the first reviewer's answer and the second's, for one item


def table(pairs: Sequence[Pair], answers: Sequence[str]) -> dict[str, dict[str, int]]:
    """Counts of items by the first reviewer's answer (outer) and the second's (inner)."""
    counts = {first: dict.fromkeys(answers, 0) for first in answers}
    for first, second in pairs:
        counts[first][second] += 1
    return counts


def kappa(pairs: Sequence[Pair]) -> float | None:
    """Cohen's kappa: (observed - chance) / (1 - chance).

    1 is full agreement, 0 what chance alone would give, below 0 less than that. None
    without items, and when both reviewers gave one and the same answer to every item:
    chance agreement is then complete and the ratio has no value.
    """
    n = len(pairs)
    if n == 0:
        return None
    observed = sum(first == second for first, second in pairs) / n
    firsts = Counter(first for first, _ in pairs)
    seconds = Counter(second for _, second in pairs)
    chance = sum(firsts[answer] * seconds[answer] for answer in firsts) / (n * n)
    if chance == 1.0:
        return None
    return (observed - chance) / (1 - chance)


def kappa_interval(
    pairs: Sequence[Pair], *, resamples: int = 2000, level: float = 0.95, seed: int = 0
) -> tuple[float, float] | None:
    """Percentile bootstrap interval of kappa: items are redrawn with replacement.

    It reflects only that these items are a finite draw. None when there is nothing to
    resample, or when kappa has no value in more than one resample in twenty.
    """
    n = len(pairs)
    if n == 0 or kappa(pairs) is None:
        return None
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(resamples):
        value = kappa([pairs[i] for i in rng.integers(0, n, size=n)])
        if value is not None:
            values.append(value)
    if len(values) < 0.95 * resamples:
        return None
    tail = (1 - level) / 2
    low, high = np.quantile(values, [tail, 1 - tail])
    return float(low), float(high)


def summarise(pairs: Sequence[Pair], answers: Sequence[str], *, seed: int = 0) -> dict[str, Any]:
    """Everything the report says about one question answered by both reviewers."""
    n = len(pairs)
    agreed = sum(first == second for first, second in pairs)
    interval = kappa_interval(pairs, seed=seed)
    return {
        "items": n,
        "agreed": agreed,
        "share": agreed / n if n else None,
        "kappa": kappa(pairs),
        "kappa_interval": None if interval is None else list(interval),
        "table": table(pairs, answers),
    }


#: A cause cell may be empty where the reviewer could not tell from the frame.
NO_CAUSE = "(none given)"
#: Items both answered below which a label type gets counts and no kappa of its own.
MIN_ITEMS_FOR_KAPPA = 30


def compare(
    first: Sequence[Judged], second: Sequence[Judged], protocol: Protocol, *, seed: int = 0
) -> dict[str, Any]:
    """Agreement of two reviewers on the items both answered, per label type and overall.

    Three questions are compared: which label fits (as outcomes, since both sheets are
    joined with the same key), the main reason, and every condition as marked or not.
    """
    by_number = {j.item.number: j for j in second}
    both = [(j, by_number[j.item.number]) for j in first if j.item.number in by_number]
    causes = [*protocol.causes, NO_CAUSE]

    def one(pairs: Sequence[tuple[Judged, Judged]]) -> dict[str, Any]:
        decided = [
            (a.outcome, b.outcome)
            for a, b in pairs
            if {a.outcome, b.outcome} <= {DATASET_ONLY, MODEL_ONLY}
        ]
        return {
            "fits": summarise([(a.outcome, b.outcome) for a, b in pairs], OUTCOMES, seed=seed),
            "cause": summarise(
                [(a.cause or NO_CAUSE, b.cause or NO_CAUSE) for a, b in pairs], causes, seed=seed
            ),
            "both_chose_one_label": {
                "items": len(decided),
                "same_label": sum(a == b for a, b in decided),
            },
            "conditions": {
                name: {
                    "first": sum(name in a.conditions for a, _ in pairs),
                    "second": sum(name in b.conditions for _, b in pairs),
                    "both": sum(name in a.conditions and name in b.conditions for a, b in pairs),
                }
                for name in protocol.conditions
            },
        }

    label_types = sorted({a.item.label_type for a, _ in both})
    shared = {a.item.number for a, _ in both}
    only_second = Counter(j.item.label_type for j in second if j.item.number not in shared)
    return {
        "answered": {"first": len(first), "second": len(second), "both": len(both)},
        "only_second_by_label_type": dict(sorted(only_second.items())),
        "all": one(both),
        "label_types": {
            t: one([(a, b) for a, b in both if a.item.label_type == t]) for t in label_types
        },
    }


def _kappa_cell(summary: Mapping[str, Any], *, enough: bool) -> str:
    if not enough:
        return "too few items"
    if summary["kappa"] is None:
        return "n/a"
    interval = summary["kappa_interval"]
    spread = "" if interval is None else f" ({interval[0]:.2f} to {interval[1]:.2f})"
    return f"{summary['kappa']:.2f}{spread}"


def _share_cell(summary: Mapping[str, Any]) -> str:
    """A percentage only where there are items enough for one to mean something."""
    if summary["items"] < MIN_ITEMS_FOR_KAPPA:
        return "too few items"
    return f"{100 * summary['share']:.0f}"


def _spread(counts: Mapping[str, int]) -> str:
    return ", ".join(f"{n:,} `{name}`" for name, n in counts.items()) or "none"


def render(
    record: Mapping[str, Any], protocol: Protocol, *, first: str, second: str, role: str
) -> str:
    """The report for a record made by ``compare``. ``first`` and ``second`` say who the
    reviewers are, in words that fit after "answered by"."""
    answered = record["answered"]
    scopes = [("all label types", record["all"]), *record["label_types"].items()]

    def rows(question: str) -> list[list[Any]]:
        return [
            [
                name,
                s[question]["items"],
                s[question]["agreed"],
                _share_cell(s[question]),
                _kappa_cell(s[question], enough=s[question]["items"] >= MIN_ITEMS_FOR_KAPPA),
            ]
            for name, s in scopes
        ]

    head = ["label type", "items both answered", "same answer", "same answer %", "kappa"]
    fits = record["all"]["fits"]["table"]
    lines = [
        "# How far two reviewers of the label disagreements agree",
        "",
        f"The sample of disagreements between zero-shot labels and the dataset (role `{role}`) "
        f"was answered by {first}, and by {second}. Both were asked the same questions about "
        "the same captioned pictures (`configs/error_analysis.yaml`), neither was given "
        "the other's answers nor the key. This report compares the two on the items both "
        "answered. Whether the second reviewer's answers can stand in for the first's on "
        "the items only the second answered is a question this comparison bears on only as "
        "far as those items are like the ones compared.",
        "",
        f"- Items answered by the first reviewer: {answered['first']:,}; by the second: "
        f"{answered['second']:,}; by both: {answered['both']:,}.",
        "- By label type, the items both answered are "
        + _spread({name: s["fits"]["items"] for name, s in record["label_types"].items()})
        + "; the items only the second answered are "
        + _spread(record["only_second_by_label_type"])
        + ".",
        "- *Same answer* is the share of items on which both gave the same answer. *Kappa* "
        "(Cohen's) sets that share against what two reviewers would reach by chance if each "
        "kept their own mix of answers: 1 is full agreement, 0 is chance. The range after "
        "it is a 95% percentile bootstrap interval over the items both answered: it "
        "describes how much this overlap, as a finite set of items, pins the number down, "
        f"and nothing about other items. A label type with fewer than {MIN_ITEMS_FOR_KAPPA} "
        "items both answered gets counts only, no percentage and no kappa.",
        "",
        "## Which label fits",
        "",
        md_table(head, rows("fits")),
        "",
        "Items by the first reviewer's answer (rows) and the second's (columns), all label "
        "types together:",
        "",
        md_table(
            ["first \\ second", *(OUTCOME_NAMES[o] for o in OUTCOMES), "all"],
            [
                [OUTCOME_NAMES[a], *(fits[a][b] for b in OUTCOMES), sum(fits[a].values())]
                for a in OUTCOMES
            ]
            + [["all", *(sum(fits[a][b] for a in OUTCOMES) for b in OUTCOMES), answered["both"]]],
        ),
        "",
        "Where each of the two named exactly one of the labels as fitting, they named the "
        "same one on "
        + "; ".join(
            f"{s['both_chose_one_label']['same_label']} of {s['both_chose_one_label']['items']} "
            f"items ({name})"
            for name, s in scopes
        )
        + ".",
        "",
        "## The main reason the choice is hard",
        "",
        md_table(head, rows("cause")),
        "",
        "## Conditions of the picture",
        "",
        "Items on which a condition was marked, all label types together.",
        "",
        md_table(
            ["condition", "first reviewer", "second reviewer", "both"],
            [
                [f"`{name}`", c["first"], c["second"], c["both"]]
                for name, c in record["all"]["conditions"].items()
            ],
        ),
        "",
        "## What this does and does not show",
        "",
        "- It compares one reviewer with one other, once. It does not say which of them is "
        "right on an item where they differ, and it is not a measure of the dataset or of "
        "the reviewed model.",
        "- The items both answered are those the first reviewer got to, in the order of the "
        "sheet, not a random part of the sample; a label type with few such items says "
        "little about that label type, and agreement on one label type says nothing "
        "measured about another.",
        "- A low kappa on *which label fits* means that the second reviewer's shares of "
        "outcomes cannot be read as what the first would have found on the other items. "
        "They remain a description of what the second reviewer answered.",
        "- The vocabulary leaves room for judgement (`both` against one label, `neither` "
        "against `unclear`); part of the difference is two readings of the same question.",
        "",
    ]
    return "\n".join(lines)
