"""Draw the wrong labels a person will look at.

A wrong label is one that differs from a defined ground truth. Within a label type the
wrong labels are grouped by the dataset's class (a stratum) and drawn from every group in
proportion to its size, so that a rare class is present and a share counted in the sample
is close to the share among all wrong labels; the small difference that the minimum per
group makes is undone by weights when shares are reported.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pyarrow as pa

from dsm.label.prompts import UNDEFINED
from dsm.review.protocol import SampleSettings


@dataclass(frozen=True)
class Item:
    """One wrong label to review."""

    number: int  # from 1, in the order of review
    image_id: str
    label_type: str
    truth: str  # the dataset's label
    predicted: str  # the model's label
    confidence: float
    a_is_truth: bool  # whether the label shown as "A" is the dataset's
    stratum_errors: int  # wrong labels of this label type with this truth in the role
    stratum_sampled: int  # how many of those were drawn

    @property
    def label_a(self) -> str:
        return self.truth if self.a_is_truth else self.predicted

    @property
    def label_b(self) -> str:
        return self.predicted if self.a_is_truth else self.truth

    @property
    def weight(self) -> float:
        """Wrong labels of the role that this item stands for."""
        return self.stratum_errors / self.stratum_sampled


@dataclass(frozen=True)
class Sample:
    items: tuple[Item, ...]
    #: label type -> truth class -> wrong labels in the role
    errors: dict[str, dict[str, int]]
    #: label type -> labels with a defined truth in the role
    defined: dict[str, int]


def allocate(sizes: Mapping[str, int], total: int, floor: int) -> dict[str, int]:
    """Split ``total`` draws over groups of the given sizes.

    Every group first gets ``floor`` (or all it has); the rest is shared in proportion to
    what is left in each group, fractions going to the largest remainders, ties to the
    group that sorts first. A total of at least the sum of sizes takes everything.
    """
    if total < 0 or floor < 0 or any(n < 0 for n in sizes.values()):
        raise ValueError("sizes, total and floor must not be negative")
    if total >= sum(sizes.values()):
        return dict(sizes)
    out = {name: min(floor, n) for name, n in sizes.items()}
    left = total - sum(out.values())
    if left < 0:
        raise ValueError(f"{total} draws cannot give {floor} to each of {len(sizes)} groups")
    room = {name: sizes[name] - out[name] for name in sizes}
    whole = sum(room.values())
    quota = {name: left * room[name] / whole for name in sizes}
    for name in sizes:
        out[name] += int(quota[name])
    short = total - sum(out.values())
    by_remainder = sorted(sizes, key=lambda name: (-(quota[name] - int(quota[name])), name))
    for name in by_remainder[:short]:
        out[name] += 1
    return out


def draw(predictions: pa.Table, label_types: Sequence[str], settings: SampleSettings) -> Sample:
    """The sample for a table with one row per image and label type.

    ``predictions`` has the columns ``image_id``, ``label_type``, ``truth``, ``predicted``
    and ``confidence``. The draw depends on the seed and on the rows, not on their order.
    Items come out label type by label type and shuffled within one: an order by class
    would tell the reviewer which of the two labels is the dataset's.
    """
    rows = sorted(predictions.to_pylist(), key=lambda row: (row["label_type"], row["image_id"]))
    keys = [(row["label_type"], row["image_id"]) for row in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("an image has two rows for one label type")
    items: list[Item] = []
    errors: dict[str, dict[str, int]] = {}
    defined: dict[str, int] = {}
    for position, label_type in enumerate(label_types):
        own = [row for row in rows if row["label_type"] == label_type]
        defined[label_type] = sum(row["truth"] != UNDEFINED for row in own)
        strata: dict[str, list[dict[str, Any]]] = {}
        for row in own:
            if row["truth"] != UNDEFINED and row["predicted"] != row["truth"]:
                strata.setdefault(row["truth"], []).append(row)
        strata = dict(sorted(strata.items()))
        errors[label_type] = {truth: len(wrong) for truth, wrong in strata.items()}
        rng = np.random.default_rng([settings.seed, position])
        counts = allocate(errors[label_type], settings.per_label_type, settings.min_per_stratum)
        chosen: list[tuple[dict[str, Any], int, int]] = []
        for truth, wrong in strata.items():
            picked = rng.choice(len(wrong), size=counts[truth], replace=False)
            chosen += [(wrong[i], len(wrong), counts[truth]) for i in sorted(picked.tolist())]
        order = rng.permutation(len(chosen))
        a_is_truth = rng.random(len(chosen)) < 0.5
        for place, index in enumerate(order.tolist()):
            row, stratum_errors, stratum_sampled = chosen[index]
            items.append(
                Item(
                    number=len(items) + 1,
                    image_id=str(row["image_id"]),
                    label_type=label_type,
                    truth=str(row["truth"]),
                    predicted=str(row["predicted"]),
                    confidence=float(row["confidence"]),
                    a_is_truth=bool(a_is_truth[place]),
                    stratum_errors=stratum_errors,
                    stratum_sampled=stratum_sampled,
                )
            )
    return Sample(items=tuple(items), errors=errors, defined=defined)


#: Columns of the sheet the reviewer fills in; the last four are the reviewer's.
SHEET_COLUMNS: tuple[str, ...] = (
    "item",
    "label_type",
    "label_a",
    "label_b",
    "fits",
    "cause",
    "conditions",
    "note",
)
KEY_COLUMNS: tuple[str, ...] = (
    "item",
    "image_id",
    "label_type",
    "truth",
    "predicted",
    "confidence",
    "a_is_truth",
    "stratum_errors",
    "stratum_sampled",
)


def sheet_rows(items: Sequence[Item]) -> list[dict[str, str]]:
    """What the reviewer sees of every item, with the answers left empty."""
    return [
        {
            "item": f"{item.number:03d}",
            "label_type": item.label_type,
            "label_a": item.label_a,
            "label_b": item.label_b,
            "fits": "",
            "cause": "",
            "conditions": "",
            "note": "",
        }
        for item in items
    ]


def key_rows(items: Sequence[Item]) -> list[dict[str, str]]:
    """What the reviewer does not see: whose label is which, and where the item came from."""
    return [
        {
            "item": f"{item.number:03d}",
            "image_id": item.image_id,
            "label_type": item.label_type,
            "truth": item.truth,
            "predicted": item.predicted,
            "confidence": repr(item.confidence),
            "a_is_truth": "1" if item.a_is_truth else "0",
            "stratum_errors": str(item.stratum_errors),
            "stratum_sampled": str(item.stratum_sampled),
        }
        for item in items
    ]


def items_from_key(rows: Sequence[Mapping[str, object]]) -> tuple[Item, ...]:
    """The items a key file describes."""
    items = tuple(
        Item(
            number=int(str(row["item"])),
            image_id=str(row["image_id"]),
            label_type=str(row["label_type"]),
            truth=str(row["truth"]),
            predicted=str(row["predicted"]),
            confidence=float(str(row["confidence"])),
            a_is_truth={"1": True, "0": False}[str(row["a_is_truth"])],
            stratum_errors=int(str(row["stratum_errors"])),
            stratum_sampled=int(str(row["stratum_sampled"])),
        )
        for row in rows
    )
    if [item.number for item in items] != list(range(1, len(items) + 1)):
        raise ValueError("the key does not number its items from 1 without gaps")
    return items
