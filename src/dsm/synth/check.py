"""The check a generated frame has to pass: a second model labels it without being told.

A vision-language model is shown the frame and one fixed question that lists the classes
of the dataset. It is not told what the frame was meant to show. The frame is kept when
the model's answer equals every label the frame carries; a label the frame does not carry
(``undefined``) is not compared. A reply that cannot be read counts as a failed check: the
filter must not keep what it could not judge.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pyarrow as pa

from dsm.label.prompts import GROUND_TRUTH_VALUES, LABEL_TYPES, UNDEFINED
from dsm.review.rater import extract

UNREADABLE = "unreadable"

CHECKS_SCHEMA = pa.schema(
    [
        pa.field("synth_id", pa.string(), nullable=False),
        *(
            pa.field(f"answer_{label_type}", pa.string(), nullable=False)
            for label_type in LABEL_TYPES
        ),
        pa.field("failed", pa.list_(pa.string()), nullable=False),
        pa.field("kept", pa.bool_(), nullable=False),
    ]
)


class AnswerError(ValueError):
    """The model's reply is not an answer to the question."""


def question() -> str:
    """The one question every frame is asked, built from the classes of the dataset."""
    lines = [
        "This photo was taken by a camera behind the windshield of a car. "
        "Label it. For each of the three properties choose exactly one of the listed values. "
        f"Choose {UNDEFINED} only when the photo does not show the property, "
        "for example the weather inside a tunnel.",
        "",
    ]
    lines += [
        f"{label_type}: {' | '.join(GROUND_TRUTH_VALUES[label_type])}" for label_type in LABEL_TYPES
    ]
    keys = ", ".join(f'"{label_type}": "..."' for label_type in LABEL_TYPES)
    lines += ["", f"Reply with one JSON object and nothing else: {{{keys}}}"]
    return "\n".join(lines)


def parse(reply: str) -> dict[str, str]:
    """label type -> the value the model chose; anything else is an :class:`AnswerError`."""
    try:
        found: dict[str, Any] = extract(reply)
    except ValueError as error:
        raise AnswerError(str(error)) from error
    if set(found) != set(LABEL_TYPES):
        raise AnswerError(f"the reply must hold exactly {LABEL_TYPES}, got {sorted(found)}")
    answer: dict[str, str] = {}
    for label_type in LABEL_TYPES:
        value = found[label_type]
        if (
            not isinstance(value, str)
            or value.strip().lower() not in GROUND_TRUTH_VALUES[label_type]
        ):
            raise AnswerError(f"{label_type}: {value!r} is not one of the listed values")
        answer[label_type] = value.strip().lower()
    return answer


def failures(carried: Mapping[str, str], answer: Mapping[str, str]) -> list[str]:
    """The label types on which the model's answer differs from a label the frame carries."""
    return [
        label_type
        for label_type in LABEL_TYPES
        if carried[label_type] != UNDEFINED and answer[label_type] != carried[label_type]
    ]


def judge(synth_id: str, carried: Mapping[str, str], reply: str) -> dict[str, object]:
    """One row of the check table for one frame."""
    if all(carried[label_type] == UNDEFINED for label_type in LABEL_TYPES):
        raise ValueError(f"{synth_id}: carries no label, so there is nothing to check")
    try:
        answer = parse(reply)
        failed = failures(carried, answer)
    except AnswerError:
        answer = dict.fromkeys(LABEL_TYPES, UNREADABLE)
        failed = [UNREADABLE]
    return {
        "synth_id": synth_id,
        **{f"answer_{label_type}": answer[label_type] for label_type in LABEL_TYPES},
        "failed": failed,
        "kept": not failed,
    }


def checks_table(rows: Sequence[Mapping[str, object]]) -> pa.Table:
    return pa.Table.from_pylist([dict(row) for row in rows], schema=CHECKS_SCHEMA)
