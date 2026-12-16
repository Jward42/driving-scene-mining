"""Counts of a synthesis run: how many frames were generated, how many passed the check."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from dsm.label.prompts import LABEL_TYPES, UNDEFINED
from dsm.reporting import md_table
from dsm.synth.check import UNREADABLE


def _share(part: int, whole: int) -> float | None:
    return part / whole if whole else None


def summarise(
    jobs: Sequence[Mapping[str, Any]], checks: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """Retention overall, per recipe and per label type.

    Every job must have exactly one check: a frame that was planned but not generated or
    not checked would otherwise drop out of the denominator and raise the share kept.
    """
    by_id = {row["synth_id"]: row for row in checks}
    if len(by_id) != len(checks) or set(by_id) != {job["synth_id"] for job in jobs}:
        raise ValueError("the checks do not cover the planned frames one to one")
    if len(by_id) != len(jobs):
        raise ValueError("duplicate frames in the plan")

    recipes: dict[str, dict[str, int]] = {}
    labels = {t: {"carried": 0, "confirmed": 0} for t in LABEL_TYPES}
    unreadable = 0
    for job in jobs:
        verdict = by_id[job["synth_id"]]
        counts = recipes.setdefault(job["recipe"], {"generated": 0, "kept": 0})
        counts["generated"] += 1
        counts["kept"] += bool(verdict["kept"])
        if UNREADABLE in verdict["failed"]:
            unreadable += 1
            # Counted against every label the frame carries: it was not confirmed.
        for label_type in LABEL_TYPES:
            if job[label_type] != UNDEFINED:
                labels[label_type]["carried"] += 1
                labels[label_type]["confirmed"] += (
                    verdict[f"answer_{label_type}"] == job[label_type]
                )
    kept = sum(counts["kept"] for counts in recipes.values())
    return {
        "generated": len(jobs),
        "kept": kept,
        "retention": _share(kept, len(jobs)),
        "unreadable_replies": unreadable,
        "recipes": {
            name: {**counts, "retention": _share(counts["kept"], counts["generated"])}
            for name, counts in recipes.items()
        },
        "label_types": {
            label_type: {**counts, "share": _share(counts["confirmed"], counts["carried"])}
            for label_type, counts in labels.items()
        },
    }


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{100 * value:.1f}%"


def render(summary: Mapping[str, Any], *, config: str, model: str) -> str:
    recipes = md_table(
        ["recipe", "generated", "kept", "retention"],
        [
            [name, counts["generated"], counts["kept"], _pct(counts["retention"])]
            for name, counts in summary["recipes"].items()
        ],
    )
    labels = md_table(
        ["label type", "frames that carry it", "confirmed by the model", "share"],
        [
            [label_type, counts["carried"], counts["confirmed"], _pct(counts["share"])]
            for label_type, counts in summary["label_types"].items()
        ],
    )
    return "\n".join(
        [
            "# Synthetic frames: what was generated and what was kept",
            "",
            f"Recipe file: `{config}`. Checking model: `{model}`.",
            "",
            f"**{summary['generated']:,} frames generated, {summary['kept']:,} kept "
            f"({_pct(summary['retention'])}).** One run; no frame was generated twice and "
            "none was dropped before the check.",
            "",
            "A frame is kept when the checking model, shown the frame and a fixed list of "
            "classes but not the intended labels, answers with every label the frame "
            "carries. A reply that could not be read counts as a failed check "
            f"({summary['unreadable_replies']} of them).",
            "",
            "## Per recipe",
            "",
            recipes,
            "",
            "## Per label type",
            "",
            "How often the model's answer equals a label the frames carry. A frame is kept "
            "only if this holds for all of its labels, so the shares below are each at "
            "least as high as the retention of the frames concerned.",
            "",
            labels,
            "",
            "## What these numbers are not",
            "",
            "- Retention is agreement between two models. It is not a measured accuracy of "
            "the labels: the checking model was not scored against human labels here.",
            "- A kept frame is one whose labels another model reads the same way. Whether "
            "the kept frames help a classifier is measured separately, on real images only.",
            "",
        ]
    )
