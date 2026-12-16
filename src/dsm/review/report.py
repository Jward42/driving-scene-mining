"""Report and record of a person's review of label disagreements: counts only, no image.

Notes of the reviewer and image ids stay with the sheet; the report says how many items
fell under each answer and what that can and cannot be taken to show.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from dsm.reporting import md_table
from dsm.review.protocol import (
    BOTH_FIT,
    DATASET_ONLY,
    MODEL_ONLY,
    NEITHER_FITS,
    OUTCOMES,
    UNCLEAR,
    Protocol,
)
from dsm.review.tally import Judged, cross_counts, outcome_shares
from dsm.triage.policy import wilson_interval, z_two_sided

OUTCOME_NAMES: dict[str, str] = {
    DATASET_ONLY: "only the dataset's label fits",
    MODEL_ONLY: "only the model's label fits",
    BOTH_FIT: "both fit",
    NEITHER_FITS: "neither fits",
    UNCLEAR: "cannot tell from the frame",
}


@dataclass(frozen=True)
class Reviewer:
    """Who answered the sheet: a person, unless a model is named."""

    model: str | None = None  # the name the model was called by
    tool: str | None = None  # the program it was reached through
    #: Items whose accepted answer came after a reply that was rejected; None if not recorded.
    retried: int | None = None

    def record(self) -> dict[str, str | int | None]:
        return {
            "kind": "person" if self.model is None else "model",
            "model": self.model,
            "tool": self.tool,
            "answered_after_a_rejected_reply": self.retried,
        }


LEVEL = 0.95
#: Pairs of dataset label and model label listed per label type.
PAIRS_SHOWN = 5


def _pct(value: float | None) -> str:
    return "n/a" if value is None or math.isnan(value) else f"{100 * value:.1f}"


def _by_type(judged: Sequence[Judged], label_types: Sequence[str]) -> dict[str, list[Judged]]:
    return {t: [j for j in judged if j.item.label_type == t] for t in label_types}


def _interval(count: int, n: int) -> tuple[float, float]:
    low, high = wilson_interval(count, n, z_two_sided(LEVEL))
    return float(low), float(high)


def _pairs(judged: Sequence[Judged]) -> list[tuple[tuple[str, str], dict[str, int]]]:
    pairs: dict[tuple[str, str], dict[str, int]] = {}
    for j in judged:
        counts = pairs.setdefault((j.item.truth, j.item.predicted), dict.fromkeys(OUTCOMES, 0))
        counts[j.outcome] += 1
    return sorted(pairs.items(), key=lambda kv: (-sum(kv[1].values()), kv[0]))


def summarise(
    judged: Sequence[Judged],
    protocol: Protocol,
    *,
    errors: Mapping[str, Mapping[str, int]],
    defined: Mapping[str, int],
    drawn: Mapping[str, int],
) -> dict[str, Any]:
    """The numbers of the report. ``errors``, ``defined`` and ``drawn`` describe the sample:
    disagreements per label type and dataset class, labels with a defined truth, items
    drawn. The weighted share of an outcome is given for a label type only when every item
    drawn of it was answered."""
    label_types = list(errors)
    record: dict[str, Any] = {"role": protocol.role, "label_types": {}}
    for label_type, own in _by_type(judged, label_types).items():
        shares = outcome_shares(own, drawn[label_type])
        confidence = {
            name: [j.item.confidence for j in own if j.outcome == name] for name in OUTCOMES
        }
        record["label_types"][label_type] = {
            "defined": defined[label_type],
            "wrong": sum(errors[label_type].values()),
            "wrong_by_class": dict(errors[label_type]),
            "drawn": drawn[label_type],
            "judged": len(own),
            "outcomes": {
                name: {
                    "items": share.count,
                    "interval": list(_interval(share.count, len(own))),
                    "weighted_share": share.weighted,
                    "median_confidence": statistics.median(confidence[name])
                    if confidence[name]
                    else None,
                }
                for name, share in shares.items()
            },
            "causes": cross_counts(own, list(protocol.causes), OUTCOMES, "cause"),
            "conditions": cross_counts(own, list(protocol.conditions), OUTCOMES, "condition"),
            "without_condition": sum(not j.conditions for j in own),
            "pairs": [
                {"truth": truth, "predicted": predicted, "outcomes": counts}
                for (truth, predicted), counts in _pairs(own)
            ],
        }
    record["with_note"] = sum(bool(j.note) for j in judged)
    return record


def render(
    record: Mapping[str, Any],
    protocol: Protocol,
    *,
    model_id: str,
    prompts: str,
    provenance: Sequence[str],
    notes: Sequence[str] = (),
    reviewer: Reviewer = Reviewer(),
) -> str:
    """The report for a record made by ``summarise``. ``provenance`` are sentences on where
    sample and sheet came from; ``notes`` are added to the limits at the end. A sheet that
    a model answered is reported in the same tables, and said to be a model's wherever a
    reader could take it for a person's."""
    by_model = reviewer.model is not None
    role = record["role"]
    types: Mapping[str, Mapping[str, Any]] = record["label_types"]
    judged = sum(t["judged"] for t in types.values())
    drawn = sum(t["drawn"] for t in types.values())
    complete = judged == drawn
    if by_model:
        title = "# A model's review of disagreements between zero-shot labels and the dataset"
        asked = (
            f"This review takes a sample of those disagreements and asks a second model, "
            f"`{reviewer.model}`"
            + (f" (reached through `{reviewer.tool}`)" if reviewer.tool else "")
            + ", which of the two labels describes the image. What it reports are that "
            "model's answers: not corrections of either side, and not a person's review. "
            'Below, "the reviewer" is that model. How far it agrees with a person on items '
            "both answered is a separate report (`error_analysis_agreement.md`), and these "
            "tables should be read with it."
        )
        blind = (
            "- **Blind to the source.** The model was given the same captioned picture a "
            "person is shown, the two labels as `A` and `B` in an order drawn at random per "
            "item, the questions and the classes of the label type. It was not told which "
            "label was the reviewed model's, nor the confidence, and was not given the key "
            "or any other answer: every item was a call of its own, started in a directory "
            "that held that one picture. The program that reaches the model was not "
            "otherwise confined, so this is what the model was given, not what it was "
            "prevented from reading. An answer was accepted only if it gave back the item "
            "number printed in the caption of the picture, which the text of the question "
            "does not contain: a check that the caption was read."
        )
        if reviewer.retried is None:
            once = " One accepted answer per item is counted."
        elif reviewer.retried == 0:
            once = " Every item was asked once."
        else:
            once = (
                f" One accepted answer per item is counted; for {reviewer.retried:,} items a "
                "reply was rejected by the rules of the sheet first and the item asked again."
            )
        alone = (
            f"{once} The same question asked again may be answered differently; how often "
            "was not measured."
        )
    else:
        title = "# A person's review of disagreements between zero-shot labels and the dataset"
        asked = (
            "This review takes a sample of those disagreements and asks one person which "
            "of the two labels describes the image. What it reports are that person's "
            "judgements, not corrections of either side."
        )
        blind = (
            "- **Blind to the source.** The reviewer saw the image and the two labels as `A` "
            "and `B`, in an order drawn at random per item, and was not shown which was the "
            "model's, nor the confidence. A reviewer who knows which confusions are common "
            "may still guess the source from the pair of labels itself; how often that "
            "happened is not known."
        )
        alone = (
            " Nobody reviewed the items a second time, so nothing here says how far two "
            "people would agree."
        )
    lines = [
        title,
        "",
        f"Encoder `{model_id}`, prompt set `{prompts}`, role `{role}`. The other reports count "
        "a zero-shot label as wrong when it differs from a defined label of the dataset. "
        "That the dataset is right in such a case is an assumption of every accuracy in "
        f"them. {asked}",
        "",
        "## How the review was done",
        "",
        f"- **Sample.** Of every label type, {protocol.sample.per_label_type} disagreements "
        "were drawn (all, where there were fewer), grouped by the dataset's class. Every "
        f"group first gave {protocol.sample.min_per_stratum} items (all it had, if it had "
        "fewer); the rest was shared in proportion to what was then left in each group. "
        "The draw is fixed by a seed.",
        blind,
        "- **Questions first.** The questions and the answers allowed were written and "
        "committed before the role was evaluated and before the sample was drawn "
        "(`configs/error_analysis.yaml`).",
        (
            f"- **One reviewer, one pass.** All {drawn:,} items drawn were answered, and the "
            "key that says which label was whose was joined after that."
            if complete
            else f"- **One reviewer, one pass, not complete.** {judged:,} of the {drawn:,} "
            "items drawn are answered in the sheet counted here. The key was joined with "
            "the sheet in this state; which items are still open may depend on the images."
        )
        + alone,
        *(f"- {sentence}" for sentence in provenance),
        "",
        "The answers to *which of the two labels describes this image*:",
        "",
        *(f"- `{word}`: {meaning}" for word, meaning in protocol.fits.items()),
        "",
        "## The sample",
        "",
        md_table(
            [
                "label type",
                "labels with a defined truth",
                "disagreements",
                "disagreements %",
                "drawn",
                "answered",
            ],
            [
                [
                    name,
                    t["defined"],
                    t["wrong"],
                    _pct(t["wrong"] / t["defined"]) if t["defined"] else "n/a",
                    t["drawn"],
                    t["judged"],
                ]
                for name, t in types.items()
            ],
        ),
        "",
        "## Which label fits, in the reviewer's judgement",
        "",
        "Items are counts in the sample. The interval is a "
        f"{100 * LEVEL:.0f}% Wilson interval of the share of items as if they were a simple "
        "random sample, which they are not quite; it is not an interval for the last "
        "column, for which none is given. The last column lets every item stand for the "
        "disagreements of the group it was drawn from, which undoes the minimum per group: "
        "it is the estimate the design gives for the share among all disagreements of the "
        "label type, and it is given only where every item drawn was answered. None of "
        "these shares is a correction to an accuracy: labels on which model and dataset "
        "agree were not reviewed.",
        "",
    ]
    rows = []
    for name, t in types.items():
        for outcome in OUTCOMES:
            o = t["outcomes"][outcome]
            low, high = o["interval"]
            rows.append(
                [
                    name,
                    OUTCOME_NAMES[outcome],
                    o["items"],
                    _pct(o["items"] / t["judged"]) if t["judged"] else "n/a",
                    f"{_pct(low)} to {_pct(high)}",
                    _pct(o["weighted_share"]),
                    "n/a" if o["median_confidence"] is None else f"{o['median_confidence']:.3f}",
                ]
            )
    lines += [
        md_table(
            [
                "label type",
                "reviewer's answer",
                "items",
                "% of items",
                "interval %",
                "reviewer's judgement, % of dataset/model disagreements (weighted)",
                "median confidence",
            ],
            rows,
        ),
        "",
        "The confidence is the model's, under the fitted scale. It was not shown to the reviewer.",
        "",
        "## What in the image makes the choice hard",
        "",
        "The main visible reason, one per answered item; none is asked for where the "
        "reviewer could not tell from the frame. These are statements about the images, "
        "not about why the model or an annotator chose a label.",
        "",
        *(f"- `{word}`: {meaning}" for word, meaning in protocol.causes.items()),
        "",
    ]
    headers = ["label type", "reason", *(OUTCOME_NAMES[o] for o in OUTCOMES), "all"]
    lines += [
        md_table(
            headers,
            [
                [name, f"`{cause}`", *(counts[o] for o in OUTCOMES), sum(counts.values())]
                for name, t in types.items()
                for cause, counts in t["causes"].items()
            ],
        ),
        "",
        "## Visible conditions of the picture",
        "",
        "Any number of conditions per item, whether or not they were the reason above, so "
        "the rows of a label type do not add up to its items.",
        "",
        *(f"- `{word}`: {meaning}" for word, meaning in protocol.conditions.items()),
        "",
        md_table(
            ["label type", "condition", *(OUTCOME_NAMES[o] for o in OUTCOMES), "all"],
            [
                row
                for name, t in types.items()
                for row in (
                    *(
                        [name, f"`{c}`", *(counts[o] for o in OUTCOMES), sum(counts.values())]
                        for c, counts in t["conditions"].items()
                    ),
                    [name, "none marked", *("" for _ in OUTCOMES), t["without_condition"]],
                )
            ],
        ),
        "",
        "## The most frequent pairs in the sample",
        "",
        f"Up to {PAIRS_SHOWN} pairs of dataset label and model label per label type, by the "
        "number of items.",
        "",
        md_table(
            ["label type", "dataset", "model", *(OUTCOME_NAMES[o] for o in OUTCOMES), "all"],
            [
                [
                    name,
                    pair["truth"],
                    pair["predicted"],
                    *(pair["outcomes"][o] for o in OUTCOMES),
                    sum(pair["outcomes"].values()),
                ]
                for name, t in types.items()
                for pair in t["pairs"][:PAIRS_SHOWN]
            ],
        ),
        "",
        "## What this does and does not show",
        "",
        "- It describes the labels on which model and dataset disagree. Labels on which "
        "they agree were not looked at, so the review cannot say how often both are wrong "
        "together, and it gives no corrected accuracy.",
        (
            "- An answer is one model's reading of one image. The reviewing model and the "
            "model under review are both trained on images with text; where they share a "
            "habit, their agreement against the dataset is not independent evidence. `both "
            "fit` means that this reviewer reported support for each label on that item."
            if by_model
            else "- An answer is one person's reading of one image at screen size. `both fit` "
            "means that this reviewer saw support for each label on that item."
        ),
        "- The reviewer saw both candidate labels. What the reviewer would have answered "
        "without them was not measured.",
        "- With this many items per label type a share is uncertain by tens of points; "
        "counts for single reasons, conditions or pairs are smaller still and are listed "
        "as counts for that reason.",
        f"- {record['with_note']:,} items carry a free-text note of the reviewer. Notes and "
        "images are not part of this report.",
        "- The review was made after the evaluation of the role, and no prompt, scale, "
        "threshold or query was changed because of it.",
        *(f"- {note}" for note in notes),
        "",
    ]
    return "\n".join(lines)
