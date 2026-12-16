"""Read a filled review sheet and count what the reviewer found.

The sheet holds the reviewer's answers by item number; the key says which of the two
labels shown was the dataset's. Joining them turns "A fits" into "only the dataset's label
fits" or "only the model's label fits". A sheet with an answer outside the vocabulary is
refused with every problem listed, so that a typing slip is not counted as a category.
"""

from __future__ import annotations

import csv
import io
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from dsm.review.protocol import FITS, OTHER, OUTCOMES, QUALITY, Protocol, outcome
from dsm.review.sample import SHEET_COLUMNS, Item

#: Where a row's cells beyond the last column end up.
_SURPLUS = "(surplus)"
#: A reviewer typing with a Chinese input method separates conditions with these.
_SEPARATORS = str.maketrans({",": ";", "；": ";", "，": ";", "、": ";"})


@dataclass(frozen=True)
class Judged:
    item: Item
    outcome: str  # one of ``OUTCOMES``
    cause: str | None  # None only when the reviewer could not tell from the frame
    conditions: tuple[str, ...]
    note: str


class SheetError(ValueError):
    """A review sheet that cannot be counted; ``problems`` lists every reason."""

    def __init__(self, problems: Sequence[str]) -> None:
        self.problems = tuple(problems)
        super().__init__(f"{len(problems)} problems in the review sheet:\n" + "\n".join(problems))


def parse_csv(text: str, *, header: Sequence[str] | None = None) -> list[dict[str, object]]:
    """The rows of a CSV file, after its header was checked against ``header`` if given.

    A spreadsheet program may drop empty cells at the end of a row; they are read as
    empty. Cells beyond the last column are kept apart for ``read_sheet`` to refuse: an
    unquoted comma in a note would otherwise lose what follows it without a word.
    """
    reader = csv.DictReader(io.StringIO(text, newline=""), restkey=_SURPLUS, restval="")
    found = list(reader.fieldnames or [])
    if header is not None and found != list(header):
        raise SheetError([f"the header is {found}, not {list(header)}"])
    return [dict(row) for row in reader]


def _canonical(words: Sequence[str]) -> dict[str, str]:
    return {word.lower(): word for word in words}


def read_sheet(
    rows: Sequence[Mapping[str, object]],
    items: Sequence[Item],
    protocol: Protocol,
    *,
    allow_unfilled: bool = False,
) -> list[Judged]:
    """The reviewer's answers, checked against the vocabulary and joined with the key.

    Answers are matched without regard to case and surrounding spaces. Every item needs
    ``fits``; an item with any other answer than ``unclear`` needs a ``cause``; the cause
    ``quality`` needs a condition; ``other``, as a cause or as a condition, needs a note.
    A row without any answer is a problem unless ``allow_unfilled``, in which case it is
    left out.
    """
    problems: list[str] = []
    by_number = {item.number: item for item in items}
    fits_words, cause_words = _canonical(FITS), _canonical(list(protocol.causes))
    condition_words = _canonical(list(protocol.conditions))
    seen: set[int] = set()
    judged: list[Judged] = []
    for line, row in enumerate(rows, start=2):  # line 1 is the header
        where = f"line {line}"
        missing = [c for c in SHEET_COLUMNS if not isinstance(row.get(c), str)]
        if missing:
            problems.append(f"{where}: no column {missing}")
            continue
        cells = {column: str(row[column]) for column in SHEET_COLUMNS}
        try:
            number = int(cells["item"])
        except ValueError:
            problems.append(f"{where}: item {cells['item']!r} is not a number")
            continue
        where = f"item {number:03d}"
        if row.get(_SURPLUS):
            problems.append(
                f"{where}: more cells than columns; a note with a comma has to be in quotes"
            )
            continue
        item = by_number.get(number)
        if item is None:
            problems.append(f"{where}: not an item of the sample")
            continue
        if number in seen:
            problems.append(f"{where}: listed twice")
            continue
        seen.add(number)
        # The reviewer's columns may be edited; the others say what was shown.
        shown = (cells["label_type"].strip(), cells["label_a"].strip(), cells["label_b"].strip())
        if shown != (item.label_type, item.label_a, item.label_b):
            problems.append(f"{where}: the labels shown differ from the key's")
            continue
        fits_given, cause_given = cells["fits"].strip(), cells["cause"].strip()
        conditions_given = [
            c.strip() for c in cells["conditions"].translate(_SEPARATORS).split(";") if c.strip()
        ]
        note = cells["note"].strip()
        if not (fits_given or cause_given or conditions_given or note):
            if not allow_unfilled:
                problems.append(f"{where}: not filled in")
            continue
        before = len(problems)
        fits = fits_words.get(fits_given.lower())
        if fits is None:
            problems.append(f"{where}: fits is {fits_given!r}, not one of {list(FITS)}")
        cause = cause_words.get(cause_given.lower()) if cause_given else None
        if cause_given and cause is None:
            problems.append(
                f"{where}: cause is {cause_given!r}, not one of {list(cause_words.values())}"
            )
        conditions: list[str] = []
        for given in conditions_given:
            condition = condition_words.get(given.lower())
            if condition is None:
                problems.append(
                    f"{where}: condition {given!r} is not one of {list(condition_words.values())}"
                )
            elif condition in conditions:
                problems.append(f"{where}: condition {condition!r} is given twice")
            else:
                conditions.append(condition)
        if fits is not None and fits != "unclear" and not cause_given:
            problems.append(f"{where}: an answer other than 'unclear' needs a cause")
        if cause == QUALITY and not conditions_given:
            problems.append(f"{where}: the cause 'quality' needs a condition")
        if (cause == OTHER or OTHER in conditions) and not note:
            problems.append(f"{where}: 'other' needs a note that says what")
        if len(problems) == before:
            assert fits is not None
            judged.append(
                Judged(
                    item=item,
                    outcome=outcome(fits, item.a_is_truth),
                    cause=cause,
                    # In the order of the vocabulary, not of typing.
                    conditions=tuple(c for c in protocol.conditions if c in conditions),
                    note=note,
                )
            )
    if not allow_unfilled:
        for number in sorted(set(by_number) - seen):
            problems.append(f"item {number:03d}: missing from the sheet")
    if problems:
        raise SheetError(problems)
    return sorted(judged, key=lambda j: j.item.number)


@dataclass(frozen=True)
class Share:
    count: int  # items of the sample
    #: Share of the disagreements of the role that these items stand for. None unless
    #: every item drawn of every group was answered.
    weighted: float | None


def outcome_shares(judged: Sequence[Judged], drawn: int) -> dict[str, Share]:
    """How often each outcome occurred among the judged items of one label type.

    ``drawn`` is the number of items drawn of that label type. The weighted share lets
    every item stand for the disagreements of the group it was drawn from: an item drawn
    as one of 2 out of 10 counts five times one drawn as one of 20 out of 20. It is the
    estimate the sampling design gives for the share among all disagreements of the label
    type, and it is only that when the sample is complete: with items unanswered, which
    ones were skipped may depend on the image, so no estimate is given.
    """
    if len(judged) > drawn:
        raise ValueError("more items judged than drawn")
    complete = drawn > 0 and len(judged) == drawn
    # One entry per group: every item of a group carries the group's size.
    total = sum({j.item.truth: j.item.stratum_errors for j in judged}.values())
    out = {}
    for name in OUTCOMES:
        own = [j for j in judged if j.outcome == name]
        weighted = sum(j.item.weight for j in own) / total if complete else None
        out[name] = Share(count=len(own), weighted=weighted)
    return out


def cross_counts(
    judged: Sequence[Judged], rows: Sequence[str], columns: Sequence[str], of: str
) -> dict[str, dict[str, int]]:
    """Counts of ``of`` ("cause" or "condition") against the outcome.

    An item has one cause and any number of conditions, so a row of conditions need not
    add up to the number of items.
    """
    table = {row: dict.fromkeys(columns, 0) for row in rows}
    for j in judged:
        names = j.conditions if of == "condition" else (() if j.cause is None else (j.cause,))
        for name in names:
            table[name][j.outcome] += 1
    return table
