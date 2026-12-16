import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml
from PIL import Image
from pydantic import ValidationError

from dsm.review import protocol, rater, report, sample, sheets, tally
from dsm.review.protocol import (
    BOTH_FIT,
    DATASET_ONLY,
    MODEL_ONLY,
    NEITHER_FITS,
    OUTCOMES,
    UNCLEAR,
    SampleSettings,
)
from tests.test_tuning import load_script

REPO_ROOT = Path(__file__).resolve().parents[1]

RAW = {
    "role": "test",
    "sample": {"per_label_type": 6, "min_per_stratum": 1, "seed": 3},
    "fits": dict.fromkeys(protocol.FITS, "What the answer means."),
    "causes": {
        "boundary": "Between the two.",
        "quality": "The picture.",
        "none": "Nothing.",
        "other": "Something else.",
    },
    "conditions": {"glare": "Washed out.", "dark": "Underexposed.", "other": "Something else."},
}
PROTOCOL = protocol.Protocol.model_validate(RAW)


def test_the_committed_protocol_is_usable_and_reviews_the_test_role() -> None:
    given = protocol.load(REPO_ROOT / "configs/error_analysis.yaml")
    assert given.role == "test"
    # About 200 items over the three label types.
    assert 3 * given.sample.per_label_type == 201
    assert tuple(given.fits) == protocol.FITS
    assert {"quality", "other"} <= set(given.causes) and "other" in given.conditions
    # Each of the two labels alone, both, neither, and "cannot tell" are different answers.
    assert len(set(given.fits.values())) == 5
    assert len(protocol.digest(REPO_ROOT / "configs/error_analysis.yaml")) == 64


def test_a_protocol_the_code_could_not_count_is_refused() -> None:
    def changed(**parts: object) -> dict[str, object]:
        return RAW | parts

    with pytest.raises(ValidationError, match="the answers to 'which label fits' are"):
        protocol.Protocol.model_validate(changed(fits={"A": "x", "B": "y"}))
    # The order is the one the reviewer is shown.
    reordered = dict(reversed(list(RAW["fits"].items())))  # type: ignore[attr-defined]
    with pytest.raises(ValidationError, match="in that order"):
        protocol.Protocol.model_validate(changed(fits=reordered))
    for needed in ("quality", "other"):
        causes = {k: v for k, v in RAW["causes"].items() if k != needed}  # type: ignore[attr-defined]
        with pytest.raises(ValidationError, match=f"causes need '{needed}'"):
            protocol.Protocol.model_validate(changed(causes=causes))
    with pytest.raises(ValidationError, match="needs conditions to name"):
        protocol.Protocol.model_validate(changed(conditions={}))
    # Several conditions are typed into one cell, separated by ";" or ",".
    for word in ("too;dark", "too,dark", " dark", ""):
        with pytest.raises(ValidationError, match="not usable as an answer"):
            protocol.Protocol.model_validate(changed(conditions={word: "x"}))
    with pytest.raises(ValidationError, match="has no definition"):
        protocol.Protocol.model_validate(changed(conditions={"dark": " "}))
    with pytest.raises(ValidationError, match="differ in more than their case"):
        protocol.Protocol.model_validate(changed(conditions={"dark": "x", "Dark": "y"}))
    with pytest.raises(ValidationError):
        protocol.Protocol.model_validate(changed(extra="x"))
    with pytest.raises(ValidationError, match="roles are"):
        protocol.Protocol.model_validate(changed(role="validation"))


def test_an_answer_means_something_only_with_the_key() -> None:
    assert protocol.outcome("A", a_is_truth=True) == DATASET_ONLY
    assert protocol.outcome("B", a_is_truth=False) == DATASET_ONLY
    assert protocol.outcome("A", a_is_truth=False) == MODEL_ONLY
    assert protocol.outcome("B", a_is_truth=True) == MODEL_ONLY
    for a_is_truth in (True, False):
        assert protocol.outcome("both", a_is_truth) == BOTH_FIT
        assert protocol.outcome("neither", a_is_truth) == NEITHER_FITS
        assert protocol.outcome("unclear", a_is_truth) == UNCLEAR


def test_draws_are_shared_in_proportion_with_a_floor() -> None:
    # 10 draws over 60, 30 and 10: exactly proportional.
    assert sample.allocate({"a": 60, "b": 30, "c": 10}, 10, 0) == {"a": 6, "b": 3, "c": 1}
    # A floor of 2 first, then the 4 left over the 58, 28 and 8 that remain: quotas of
    # 2.47, 1.19 and 0.34 give 2, 1, 0 and the last draw to the largest remainder.
    assert sample.allocate({"a": 60, "b": 30, "c": 10}, 10, 2) == {"a": 5, "b": 3, "c": 2}
    # A group smaller than the floor gives all it has.
    assert sample.allocate({"a": 50, "b": 1}, 5, 2) == {"a": 4, "b": 1}
    # Ties go to the group that sorts first, whatever the order given.
    assert sample.allocate({"b": 5, "a": 5}, 3, 0) == {"b": 1, "a": 2}
    # Asking for more than there is takes everything.
    assert sample.allocate({"a": 2, "b": 3}, 9, 1) == {"a": 2, "b": 3}
    assert sample.allocate({}, 4, 1) == {}
    for sizes, total, floor in (({"a": 9, "b": 9, "c": 9}, 2, 1), ({"a": 3}, -1, 0)):
        with pytest.raises(ValueError):
            sample.allocate(sizes, total, floor)
    rng = np.random.default_rng(0)
    for _ in range(200):
        sizes = {f"g{i}": int(n) for i, n in enumerate(rng.integers(0, 40, rng.integers(1, 7)))}
        total, floor = int(rng.integers(0, 60)), int(rng.integers(0, 3))
        if sum(min(floor, n) for n in sizes.values()) > total < sum(sizes.values()):
            continue
        got = sample.allocate(sizes, total, floor)
        assert sum(got.values()) == min(total, sum(sizes.values()))
        assert all(min(floor, sizes[g]) <= got[g] <= sizes[g] for g in sizes)


def predictions(n: int = 120) -> pa.Table:
    """Two label types. In the first every image is wrong: 90 "x" called "y", 24 "y" called
    "x", 6 "z" called "x". In the second every third image is wrong and every fifth has no
    defined truth."""
    rows = []
    for i in range(n):
        truth = "x" if i < 90 else ("y" if i < 114 else "z")
        rows.append(
            {
                "image_id": f"img-{i:03d}",
                "label_type": "first",
                "truth": truth,
                "predicted": "y" if truth == "x" else "x",
                "confidence": 0.5 + i / 1000,
            }
        )
        truth = "undefined" if i % 5 == 0 else "p"
        rows.append(
            {
                "image_id": f"img-{i:03d}",
                "label_type": "second",
                "truth": truth,
                "predicted": "q" if i % 3 == 0 else "p",
                "confidence": 0.9,
            }
        )
    return pa.Table.from_pylist(rows)


SETTINGS = SampleSettings(per_label_type=20, min_per_stratum=2, seed=11)


def test_the_sample_is_stratified_blind_and_repeatable() -> None:
    table = predictions()
    drawn = sample.draw(table, ["first", "second"], SETTINGS)
    assert drawn.errors == {"first": {"x": 90, "y": 24, "z": 6}, "second": {"p": 32}}
    assert drawn.defined == {"first": 120, "second": 96}
    first = [item for item in drawn.items if item.label_type == "first"]
    second = [item for item in drawn.items if item.label_type == "second"]
    # Numbered from 1, label type by label type.
    assert [item.number for item in drawn.items] == list(range(1, 41))
    assert drawn.items[:20] == tuple(first)
    # 2 each first; the 14 left over 88, 22 and 4: 10.8, 2.7 and 0.5 give 10, 2, 0 and the
    # two draws left to the largest remainders.
    assert Counter(item.truth for item in first) == {"x": 13, "y": 5, "z": 2}
    assert {(i.truth, i.stratum_errors, i.stratum_sampled) for i in first} == {
        ("x", 90, 13),
        ("y", 24, 5),
        ("z", 6, 2),
    }
    # Every item stands for the wrong labels of its group; together for all of them.
    assert sum(item.weight for item in first) == pytest.approx(120)
    assert len({item.image_id for item in first}) == 20
    # Only wrong labels with a defined truth are drawn.
    assert len(second) == 20
    assert all(item.truth == "p" and item.predicted == "q" for item in second)
    by_id = {(r["label_type"], r["image_id"]): r for r in table.to_pylist()}
    for item in drawn.items:
        row = by_id[(item.label_type, item.image_id)]
        assert (item.truth, item.predicted, item.confidence) == (
            row["truth"],
            row["predicted"],
            row["confidence"],
        )
    # Not in blocks of one class, which would give the dataset's label away, and with the
    # dataset's label on either side.
    order = [item.truth for item in first]
    runs = [truth for place, truth in enumerate(order) if place == 0 or order[place - 1] != truth]
    # The most frequent class comes back after other classes several times over.
    assert runs.count("x") >= 4 and len(runs) > 3 + 4
    sides = Counter(item.a_is_truth for item in drawn.items)
    assert sides[True] >= 10 and sides[False] >= 10 and sides[True] + sides[False] == 40
    for item in drawn.items:
        assert {item.label_a, item.label_b} == {item.truth, item.predicted}
        assert (item.label_a == item.truth) == item.a_is_truth

    # The same rows in another order give the same sample; another seed another one.
    shuffled = table.take(np.random.default_rng(5).permutation(table.num_rows))
    assert sample.draw(shuffled, ["first", "second"], SETTINGS) == drawn
    other = sample.draw(table, ["first", "second"], SETTINGS.model_copy(update={"seed": 12}))
    assert other.errors == drawn.errors
    # Other images, not the same ones in another order or on other sides.
    for label_type in ("first", "second"):
        assert {i.image_id for i in other.items if i.label_type == label_type} != {
            i.image_id for i in drawn.items if i.label_type == label_type
        }
    # A label type is drawn the same whatever comes after it.
    assert sample.draw(table, ["first"], SETTINGS).items == tuple(first)
    # Fewer wrong labels than asked for: all of them.
    everything = sample.draw(table, ["second"], SettingsOf(per_label_type=50))
    assert len(everything.items) == 32 and {i.weight for i in everything.items} == {1.0}
    with pytest.raises(ValueError, match="two rows for one label type"):
        sample.draw(pa.concat_tables([table, table.slice(0, 1)]), ["first"], SETTINGS)


def SettingsOf(**changes: int) -> SampleSettings:  # noqa: N802
    return SETTINGS.model_copy(update=changes)


def test_sheet_and_key_split_what_the_reviewer_sees_from_what_decides() -> None:
    drawn = sample.draw(predictions(), ["first", "second"], SETTINGS)
    sheet = sample.sheet_rows(drawn.items)
    key = sample.key_rows(drawn.items)
    assert tuple(sheet[0]) == sample.SHEET_COLUMNS and tuple(key[0]) == sample.KEY_COLUMNS
    item = drawn.items[0]
    assert sheet[0] == {
        "item": "001",
        "label_type": "first",
        "label_a": item.label_a,
        "label_b": item.label_b,
        "fits": "",
        "cause": "",
        "conditions": "",
        "note": "",
    }
    # Nothing in the sheet says which label is whose or how sure the model was.
    hidden = {"image_id", "truth", "predicted", "confidence", "a_is_truth"}
    assert not hidden & set(sheet[0])
    # The key gives the items back exactly, the confidence to the last digit.
    assert sample.items_from_key(key) == drawn.items
    with pytest.raises(ValueError, match="from 1 without gaps"):
        sample.items_from_key(key[1:])


def filled(items: tuple[sample.Item, ...], answers: dict[int, tuple[str, str, str, str]]) -> list:
    rows = sample.sheet_rows(items)
    for number, (fits, cause, conditions, note) in answers.items():
        rows[number - 1] |= {"fits": fits, "cause": cause, "conditions": conditions, "note": note}
    return rows


def four_items() -> tuple[sample.Item, ...]:
    """Two groups of one label type: "x" with 30 wrong labels and 3 drawn, "y" with 4 wrong
    labels and 1 drawn. Label A is the dataset's for items 1 and 4."""

    def item(number: int, truth: str, a_is_truth: bool, errors: int, sampled: int) -> sample.Item:
        return sample.Item(
            number=number,
            image_id=f"img-{number}",
            label_type="first",
            truth=truth,
            predicted="z",
            confidence=number / 10,
            a_is_truth=a_is_truth,
            stratum_errors=errors,
            stratum_sampled=sampled,
        )

    return (
        item(1, "x", True, 30, 3),
        item(2, "x", False, 30, 3),
        item(3, "x", False, 30, 3),
        item(4, "y", True, 4, 1),
    )


def test_answers_are_read_with_the_key_and_counted_with_weights() -> None:
    items = four_items()
    rows = filled(
        items,
        {
            1: ("A", "none", "", ""),
            # Case and spaces do not matter; conditions come back in the protocol's order.
            2: (" a ", "QUALITY", "dark; Glare", ""),
            3: ("both", "boundary", "", "dusk"),
            4: ("unclear", "", "dark", ""),
        },
    )
    judged = tally.read_sheet(rows, items, PROTOCOL)
    assert [j.outcome for j in judged] == [DATASET_ONLY, MODEL_ONLY, BOTH_FIT, UNCLEAR]
    assert [j.cause for j in judged] == ["none", "quality", "boundary", None]
    assert judged[1].conditions == ("glare", "dark") and judged[2].note == "dusk"
    # Rows may come in any order.
    assert tally.read_sheet(rows[::-1], items, PROTOCOL) == judged

    shares = tally.outcome_shares(judged, 4)
    assert [shares[name].count for name in OUTCOMES] == [1, 1, 1, 0, 1]
    # Each "x" item stands for 10 disagreements, the "y" item for 4: 34 in all.
    assert shares[DATASET_ONLY].weighted == pytest.approx(10 / 34)
    assert shares[UNCLEAR].weighted == pytest.approx(4 / 34)
    assert shares[NEITHER_FITS].weighted == 0.0
    assert sum(s.weighted for s in shares.values()) == pytest.approx(1.0)  # type: ignore[misc]
    # With an item unanswered there are counts and no estimate: which item was skipped may
    # depend on the image. That holds whether a whole group is missing or part of one.
    for answered in (judged[1:], judged[:3], []):
        partial = tally.outcome_shares(answered, 4)
        assert sum(share.count for share in partial.values()) == len(answered)
        assert all(share.weighted is None for share in partial.values())
    assert all(share.weighted is None for share in tally.outcome_shares([], 0).values())
    with pytest.raises(ValueError, match="more items judged than drawn"):
        tally.outcome_shares(judged, 3)

    causes = tally.cross_counts(judged, list(PROTOCOL.causes), OUTCOMES, "cause")
    assert causes["quality"][MODEL_ONLY] == 1 and sum(causes["other"].values()) == 0
    # No cause is counted where none was asked for.
    assert sum(sum(row.values()) for row in causes.values()) == 3
    conditions = tally.cross_counts(judged, list(PROTOCOL.conditions), OUTCOMES, "condition")
    assert conditions["dark"] == dict.fromkeys(OUTCOMES, 0) | {MODEL_ONLY: 1, UNCLEAR: 1}
    assert conditions["glare"][MODEL_ONLY] == 1


def test_a_sheet_with_a_slip_is_refused_with_every_problem_named() -> None:
    items = four_items()
    good = {
        1: ("A", "none", "", ""),
        2: ("B", "quality", "dark", ""),
        # Naming the class that fits is welcome and not required.
        3: ("neither", "boundary", "", ""),
        # Conditions typed with a Chinese input method are separated by its punctuation.
        4: ("both", "other", "glare\uff1bdark\uff0c other", "what it was"),
    }
    read = tally.read_sheet(filled(items, good), items, PROTOCOL)
    assert len(read) == 4 and read[3].conditions == ("glare", "dark", "other")

    def problems(answers: dict[int, tuple[str, str, str, str]], **options: bool) -> tuple[str, ...]:
        with pytest.raises(tally.SheetError) as refused:
            tally.read_sheet(filled(items, good | answers), items, PROTOCOL, **options)
        return refused.value.problems

    assert problems({1: ("C", "none", "", "")}) == (
        "item 001: fits is 'C', not one of ['A', 'B', 'both', 'neither', 'unclear']",
    )
    assert "cause is 'glare'" in problems({1: ("A", "glare", "", "")})[0]
    assert "condition 'foggy' is not one of" in problems({1: ("A", "none", "foggy", "")})[0]
    assert "given twice" in problems({1: ("A", "none", "dark;DARK", "")})[0]
    for fits in ("A", "both", "neither"):
        assert problems({1: (fits, "", "", "")}) == (
            "item 001: an answer other than 'unclear' needs a cause",
        )
    assert problems({1: ("A", "quality", "", "")}) == (
        "item 001: the cause 'quality' needs a condition",
    )
    # "other" says nothing by itself, as a cause or as a condition.
    for cause, conditions in (("other", ""), ("none", "dark;other")):
        assert problems({1: ("A", cause, conditions, "")}) == (
            "item 001: 'other' needs a note that says what",
        )
    # An image nobody can judge needs no cause.
    assert len(
        tally.read_sheet(filled(items, good | {1: ("unclear", "", "", "")}), items, PROTOCOL)
    )
    # All problems of a sheet at once, and an empty row is one of them.
    found = problems({1: ("", "", "", ""), 2: ("x", "y", "z", "")})
    assert found[0] == "item 001: not filled in" and len(found) == 4
    with pytest.raises(tally.SheetError, match="4 problems in the review sheet"):
        tally.read_sheet(
            filled(items, good | {1: ("", "", "", ""), 2: ("x", "y", "z", "")}), items, PROTOCOL
        )
    # Counting what is there so far leaves the empty rows out and still refuses a slip.
    partial = tally.read_sheet(
        filled(items, good | {1: ("", "", "", "")}), items, PROTOCOL, allow_unfilled=True
    )
    assert [j.item.number for j in partial] == [2, 3, 4]
    assert problems({1: ("", "", "", ""), 2: ("x", "none", "", "")}, allow_unfilled=True) == (
        "item 002: fits is 'x', not one of ['A', 'B', 'both', 'neither', 'unclear']",
    )

    rows = filled(items, good)
    with pytest.raises(tally.SheetError, match="item 004: missing from the sheet"):
        tally.read_sheet(rows[:3], items, PROTOCOL)
    assert len(tally.read_sheet(rows[:3], items, PROTOCOL, allow_unfilled=True)) == 3
    with pytest.raises(tally.SheetError, match="item 001: listed twice"):
        tally.read_sheet([*rows, rows[0]], items, PROTOCOL)
    with pytest.raises(tally.SheetError, match="item 009: not an item of the sample"):
        tally.read_sheet([*rows, rows[0] | {"item": "9"}], items, PROTOCOL)
    with pytest.raises(tally.SheetError, match="line 2: item 'one' is not a number"):
        tally.read_sheet([rows[0] | {"item": "one"}, *rows[1:]], items, PROTOCOL)
    # A sheet whose labels were swapped or edited no longer says what was shown.
    swapped = rows[0] | {"label_a": rows[0]["label_b"], "label_b": rows[0]["label_a"]}
    with pytest.raises(tally.SheetError, match="item 001: the labels shown differ from the key"):
        tally.read_sheet([swapped, *rows[1:]], items, PROTOCOL)
    without = [{k: v for k, v in row.items() if k != "note"} for row in rows]
    with pytest.raises(tally.SheetError, match=r"line 2: no column \['note'\]"):
        tally.read_sheet(without, items, PROTOCOL)


def as_csv(rows: list[dict[str, str]], end: str = "\r\n") -> str:
    lines = [",".join(sample.SHEET_COLUMNS), *(",".join(row.values()) for row in rows)]
    return end.join(lines) + end


def test_a_sheet_survives_what_a_spreadsheet_program_does_to_it() -> None:
    items = four_items()
    good = {
        1: ("A", "none", "", ""),
        2: ("B", "quality", "dark", ""),
        3: ("neither", "boundary", "", ""),
        4: ("both", "none", "", ""),
    }
    rows = filled(items, good)
    expected = tally.read_sheet(rows, items, PROTOCOL)

    def read(text: str) -> list[tally.Judged]:
        return tally.read_sheet(tally.parse_csv(text, header=sample.SHEET_COLUMNS), items, PROTOCOL)

    plain = as_csv(rows)
    assert read(plain) == expected and read(as_csv(rows, "\n")) == expected
    # Leading zeros of the item number dropped, a trailing space, and the empty cells at the
    # end of a row left out altogether.
    mangled = plain.replace("001,", "1,").replace(",none,,", ",none ,,")
    assert mangled != plain and read(mangled) == expected
    trimmed = "\r\n".join(line.rstrip(",") for line in plain.splitlines()) + "\r\n"
    assert (
        trimmed.splitlines()[1].count(",") < 7
        and read(trimmed.replace(trimmed.splitlines()[0], ",".join(sample.SHEET_COLUMNS)))
        == expected
    )
    # A note in quotes may hold a comma and a line break.
    quoted = plain.replace("B,quality,dark,", 'B,quality,dark,"too dark, even\r\nfor a person"')
    assert read(quoted)[1].note == "too dark, even\r\nfor a person"
    # Without the quotes the row has a cell too many, and what follows the comma would be
    # lost without a word.
    with pytest.raises(tally.SheetError, match="item 002: more cells than columns"):
        read(plain.replace("B,quality,dark,", "B,quality,dark,too dark, even for a person"))
    # The header is checked once, before any row: a sheet without rows is not "nothing to do".
    for header in ("item,label_type,label_a,label_b,fits,cause,conditions", "", "a,b"):
        with pytest.raises(tally.SheetError, match="the header is"):
            tally.parse_csv(header + "\r\n", header=sample.SHEET_COLUMNS)
    doubled = ",".join([*sample.SHEET_COLUMNS, "note"])
    with pytest.raises(tally.SheetError, match="the header is"):
        tally.parse_csv(
            plain.replace(",".join(sample.SHEET_COLUMNS), doubled), header=sample.SHEET_COLUMNS
        )
    # A key file is read by the same function, with whatever columns it has.
    assert tally.parse_csv("a,b\r\n1,2\r\n") == [{"a": "1", "b": "2"}]


def test_report_gives_counts_and_no_image() -> None:
    items = four_items()
    judged = tally.read_sheet(
        filled(
            items,
            {
                1: ("A", "none", "", ""),
                2: ("A", "quality", "dark", "the note of the reviewer"),
                3: ("both", "boundary", "", ""),
                4: ("unclear", "", "dark", ""),
            },
        ),
        items,
        PROTOCOL,
    )
    record = report.summarise(
        judged,
        PROTOCOL,
        errors={"first": {"x": 30, "y": 4}},
        defined={"first": 100},
        drawn={"first": 4},
    )
    first = record["label_types"]["first"]
    assert (first["defined"], first["wrong"], first["drawn"], first["judged"]) == (100, 34, 4, 4)
    # The record names what the reviewer found, not who was wrong.
    assert list(first["outcomes"]) == [
        "dataset_only",
        "model_only",
        "both_fit",
        "neither_fits",
        "unclear",
    ]
    dataset_only = first["outcomes"][DATASET_ONLY]
    assert dataset_only["items"] == 1 and dataset_only["weighted_share"] == pytest.approx(10 / 34)
    # The 95% Wilson interval of 1 in 4, worked out separately.
    assert dataset_only["interval"] == pytest.approx([0.04559, 0.69936], abs=1e-5)
    assert dataset_only["median_confidence"] == 0.1
    assert first["outcomes"][NEITHER_FITS] == {
        "items": 0,
        "interval": pytest.approx([0.0, 0.48989], abs=1e-5),
        "weighted_share": 0.0,
        "median_confidence": None,
    }
    assert first["causes"]["quality"][MODEL_ONLY] == 1
    assert first["conditions"]["dark"] == dict.fromkeys(OUTCOMES, 0) | {MODEL_ONLY: 1, UNCLEAR: 1}
    assert first["without_condition"] == 2 and record["with_note"] == 1
    assert first["pairs"][0] == {
        "truth": "x",
        "predicted": "z",
        "outcomes": dict.fromkeys(OUTCOMES, 0) | {DATASET_ONLY: 1, MODEL_ONLY: 1, BOTH_FIT: 1},
    }
    # Counts only, in the record as in the report: no image id and no note.
    written = json.dumps(record, allow_nan=False)
    assert "img-" not in written and "the note of the reviewer" not in written

    text = report.render(
        record,
        PROTOCOL,
        model_id="model",
        prompts="v9",
        provenance=["Where the sample came from."],
        notes=["A limit of this run."],
    )
    assert "Encoder `model`, prompt set `v9`, role `test`" in text
    assert "| first | 100 | 34 | 34.0 | 4 | 4 |" in text
    assert (
        "| first | only the dataset's label fits | 1 | 25.0 | 4.6 to 69.9 | 29.4 | 0.100 |" in text
    )
    assert "| first | neither fits | 0 | 0.0 | 0.0 to 49.0 | 0.0 | n/a |" in text
    assert "| first | `quality` | 0 | 1 | 0 | 0 | 0 | 1 |" in text
    assert "| first | `dark` | 0 | 1 | 0 | 0 | 1 | 2 |" in text
    assert "| first | none marked |  |  |  |  |  | 2 |" in text
    assert "| first | x | z | 1 | 1 | 1 | 0 | 0 | 3 |" in text
    assert "All 4 items drawn were answered, and the key" in text
    assert "reviewer's judgement, % of dataset/model disagreements (weighted)" in text
    assert "it gives no corrected accuracy" in text
    assert "- Where the sample came from." in text and "- A limit of this run." in text
    assert "1 items carry a free-text note" in text
    # Counts only: no image id and no note.
    assert "img-" not in text and "the note of the reviewer" not in text

    # The same record of a sheet a model answered: said to be a model's in the title, in
    # how it was done and in what it shows, with the tool it was reached through.
    by_model = report.render(
        record,
        PROTOCOL,
        model_id="model",
        prompts="v9",
        provenance=[],
        reviewer=report.Reviewer(model="second-model", tool="tool 1.2"),
    )
    assert by_model.startswith("# A model's review of disagreements")
    assert "a second model, `second-model` (reached through `tool 1.2`), which" in by_model
    assert "gave back the item number printed in the caption of the picture" in by_model
    assert "not what it was prevented from reading" in by_model
    # How often a reply was rejected first is said as far as the run recorded it.
    assert "One accepted answer per item is counted." in by_model
    assert "Every item was asked once" not in by_model

    def asked(retried: int) -> str:
        reviewer = report.Reviewer(model="second-model", retried=retried)
        return report.render(
            record, PROTOCOL, model_id="model", prompts="v9", provenance=[], reviewer=reviewer
        )

    assert "Every item was asked once." in asked(0)
    assert "for 3 items a reply was rejected" in asked(3)
    assert "Every item was asked once" not in asked(3)
    assert "is not independent evidence" in by_model
    assert "one person" not in by_model and "two people would agree" not in by_model
    assert (
        "| first | only the dataset's label fits | 1 | 25.0 | 4.6 to 69.9 | 29.4 | 0.100 |"
        in by_model
    )
    assert report.Reviewer().record()["kind"] == "person"

    # A sheet that is not complete is reported as that, with counts and without the estimate
    # for all disagreements.
    partly = report.summarise(
        judged[:3],
        PROTOCOL,
        errors={"first": {"x": 30, "y": 4}},
        defined={"first": 100},
        drawn={"first": 4},
    )
    assert partly["label_types"]["first"]["outcomes"][DATASET_ONLY]["weighted_share"] is None
    text = report.render(partly, PROTOCOL, model_id="m", prompts="v", provenance=[])
    assert "not complete.** 3 of the 4 items drawn are answered" in text
    assert (
        "| first | only the dataset's label fits | 1 | 33.3 | 6.1 to 79.2 | n/a | 0.100 |" in text
    )
    assert "All 4 items" not in text
    # Nothing answered yet: the report can still be written.
    empty = report.summarise(
        [], PROTOCOL, errors={"first": {"x": 30}}, defined={"first": 0}, drawn={"first": 4}
    )
    assert empty["label_types"]["first"]["outcomes"][DATASET_ONLY]["weighted_share"] is None
    text = report.render(empty, PROTOCOL, model_id="m", prompts="v", provenance=[])
    assert "| first | only the dataset's label fits | 0 | n/a | 0.0 to 100.0 | n/a | n/a |" in text


def test_pictures_carry_the_two_labels_and_nothing_else() -> None:
    item = four_items()[1]
    assert sheets.caption(item) == "002   first   A: z   B: x"
    assert sheets.file_name(item) == "item_002.jpg"
    pixels = np.random.default_rng(0).integers(0, 255, (40, 300, 3), dtype=np.uint8)
    out = sheets.captioned(Image.fromarray(pixels), "002   first   A: z   B: x", font_size=10)
    assert out.size == (300, 60)
    result = np.asarray(out)
    # The picture is below the band, pixel for pixel; the band is white with dark text.
    assert (result[20:] == pixels).all()
    assert (result[:20] == 255).mean() > 0.5 and (result[:20] < 128).any()

    classes = {"first": ["x", "y", "z"]}
    page = sheets.gallery(four_items(), PROTOCOL, "images", classes)
    assert page.count("<img ") == 4 and 'src="images/item_003.jpg"' in page
    assert "<code>boundary</code>: Between the two." in page
    assert "<title>Review of label disagreements</title>" in page
    # Every class a label can be, so that "neither" can name one.
    assert "<li><code>first</code>: x, y, z</li>" in page
    # Nothing of the key is on the page.
    assert "img-" not in page and "0.2" not in page
    escaped = sheets.gallery(
        four_items(),
        PROTOCOL.model_copy(update={"conditions": {"dark": "a < b"}}),
        "images",
        {"a & b": ["<c>"]},
    )
    assert "a &lt; b" in escaped and "a &amp; b" in escaped and "&lt;c&gt;" in escaped


class ReviewRun:
    """A directory laid out like the repository after an evaluation: the protocol, the
    table of labels, the images it names and the record of the evaluation, each where the
    scripts look by default. The scripts are run from that directory."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.root = tmp_path
        self.config = tmp_path / "configs" / "error_analysis.yaml"
        self.predictions = tmp_path / "artifacts" / "final" / "dev" / "predictions.parquet"
        self.evaluation = tmp_path / "reports" / "final_dev.json"
        for path in (self.config, self.predictions, self.evaluation):
            path.parent.mkdir(parents=True)
        monkeypatch.chdir(tmp_path)
        self.config.write_text(yaml.safe_dump(RAW | {"role": "dev"}, sort_keys=False))
        table = predictions()
        pq.write_table(table, self.predictions)
        # The evaluation took the digest of the protocol before it produced anything, under
        # the name the file has from the directory the evaluation ran in.
        self.evaluation.write_text(
            json.dumps(
                {
                    "role": "dev",
                    "frozen": {
                        "files": {"configs/error_analysis.yaml": protocol.digest(self.config)}
                    },
                }
            )
        )
        # The dev role is the official "val" split.
        images = tmp_path / "images" / "val"
        images.mkdir(parents=True)
        for image_id in set(table["image_id"].to_pylist()):
            Image.new("RGB", (64, 36), "gray").save(images / f"{image_id}.jpg")
        (tmp_path / "embed.yaml").write_text(
            yaml.safe_dump({"selected": {"name": "m", "pretrained": "p", "resize_mode": "squash"}})
        )
        (tmp_path / "labeling.yaml").write_text(yaml.safe_dump({"frozen_prompts": "v9"}))
        self.out = tmp_path / "review"
        self.key = tmp_path / "review_key"
        # Config, record and table are found where they are by default.
        self.sample_command = [
            *("--images-root", str(tmp_path / "images")),
            *("--out-dir", str(self.out)),
            *("--key-dir", str(self.key)),
        ]
        self.report_command = [
            *("--config", str(self.config)),
            *("--encoder", str(tmp_path / "embed.yaml")),
            *("--labeling", str(tmp_path / "labeling.yaml")),
            *("--review-dir", str(self.out)),
            *("--key-dir", str(self.key)),
            *("--report", str(tmp_path / "written" / "error_analysis.md")),
            *("--metrics", str(tmp_path / "written" / "error_analysis.json")),
        ]
        self.sampling = load_script("error_sample")
        monkeypatch.setattr(self.sampling, "LABEL_TYPES", ("first", "second"))
        monkeypatch.setattr(self.sampling, "scoreable_classes", lambda label_type: ("x", "y"))

    def sheet(self) -> list[dict[str, str]]:
        with open(self.out / "review.csv", encoding="utf-8-sig", newline="") as fh:
            return list(csv.DictReader(fh))

    def write_sheet(self, rows: list[dict[str, str]]) -> None:
        with open(self.out / "review.csv", "w", encoding="utf-8-sig", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(sample.SHEET_COLUMNS))
            writer.writeheader()
            writer.writerows(rows)

    def files(self) -> dict[str, bytes]:
        return {
            p.relative_to(self.root).as_posix(): p.read_bytes()
            for directory in (self.out, self.key)
            for p in sorted(directory.rglob("*"))
            if p.is_file()
        }


def test_sample_script_lays_out_sheet_and_pictures_and_keeps_the_key_apart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run = ReviewRun(tmp_path, monkeypatch)
    script = run.sampling
    script.main(run.sample_command)
    assert "dev: 12 items of 152 disagreements" in capsys.readouterr().out
    # What the reviewer is given holds nothing of the key.
    assert sorted(run.files()) == [
        *(f"review/images/item_{n:03d}.jpg" for n in range(1, 13)),
        "review/review.csv",
        "review/review.html",
        "review_key/key.csv",
        "review_key/sample.json",
    ]
    rows = run.sheet()
    assert [row["item"] for row in rows] == [f"{n:03d}" for n in range(1, 13)]
    assert all(
        row["fits"] == row["cause"] == row["conditions"] == row["note"] == "" for row in rows
    )
    # A spreadsheet program takes the file for UTF-8 from its first bytes.
    assert (run.out / "review.csv").read_bytes().startswith(b"\xef\xbb\xbf")
    with Image.open(run.out / "images" / "item_001.jpg") as image:
        assert image.size == (64, 36 + 64)
    assert "<li><code>first</code>: x, y</li>" in (run.out / "review.html").read_text()
    record = json.loads((run.key / "sample.json").read_text())
    assert record["role"] == "dev" and record["drawn"] == {"first": 6, "second": 6}
    assert record["errors"]["first"] == {"x": 90, "y": 24, "z": 6}
    assert record["protocol_sha256"] == protocol.digest(run.config)
    assert record["sample"] == RAW["sample"]

    # A second draw is refused: the first sheet may be half filled in.
    before = run.files()
    with pytest.raises(SystemExit, match="is not empty: a sample was laid out there before"):
        script.main(run.sample_command)
    assert run.files() == before
    (run.out / "review.csv").unlink()
    for name in (run.out / "images").iterdir():
        name.unlink()
    (run.out / "images").rmdir()
    (run.out / "review.html").unlink()
    with pytest.raises(SystemExit, match="review_key is not empty"):
        script.main(run.sample_command)

    def refused(name: str, message: str, change: object, *arguments: str) -> None:
        other = ReviewRun(tmp_path / name, monkeypatch)
        change(other)  # type: ignore[operator]
        with pytest.raises(SystemExit, match=message):
            other.sampling.main([*other.sample_command, *arguments])
        assert not other.out.exists() and not other.key.exists()

    refused("a", "evaluate the dev role first", lambda r: r.predictions.unlink())
    refused("b", "evaluate the dev role first", lambda r: r.evaluation.unlink())
    refused(
        "c",
        "12 images are missing",
        lambda r: [path.unlink() for path in (r.root / "images" / "val").glob("*.jpg")],
    )
    # The questions were fixed before the evaluation; a remark added since is a change.
    refused(
        "d",
        "is not the file whose digest .* recorded before the dev role was evaluated",
        lambda r: r.config.write_text(r.config.read_text() + "# a remark\n"),
    )
    # An evaluation that knew nothing of this file, or of another role, does not vouch for it.
    refused(
        "e",
        "is not the file whose digest",
        lambda r: r.evaluation.write_text(json.dumps({"role": "dev", "frozen": {"files": {}}})),
    )
    refused(
        "f",
        "is not the file whose digest",
        lambda r: r.evaluation.write_text(r.evaluation.read_text().replace('"dev"', '"test"')),
    )
    # The key is not handed over with the sheet.
    refused(
        "g",
        "must not lie inside what the reviewer is given",
        lambda r: None,
        "--key-dir",
        str(tmp_path / "g" / "review" / "key"),
    )
    refused(
        "h",
        "must not lie inside what the reviewer is given",
        lambda r: None,
        "--key-dir",
        str(tmp_path / "h" / "review"),
    )
    # The record names the file by its path from the directory the evaluation ran in. The
    # same file given as an absolute path is still that file; a record that names it in
    # another way does not vouch for it.
    other = ReviewRun(tmp_path / "i", monkeypatch)
    other.sampling.main([*other.sample_command, "--config", str(other.config)])
    assert (other.key / "key.csv").is_file() and (other.out / "review.csv").is_file()
    refused(
        "j",
        "is not the file whose digest",
        lambda r: r.evaluation.write_text(
            json.dumps(
                {
                    "role": "dev",
                    "frozen": {"files": {r.config.as_posix(): protocol.digest(r.config)}},
                }
            )
        ),
    )


def test_report_script_counts_a_filled_sheet_and_refuses_a_changed_protocol(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run = ReviewRun(tmp_path, monkeypatch)
    run.sampling.main(run.sample_command)
    script = load_script("error_report")
    with pytest.raises(SystemExit, match="12 problems in the review sheet"):
        script.main(run.report_command)
    assert not (tmp_path / "written").exists()

    rows = run.sheet()
    with open(run.key / "key.csv", encoding="utf-8-sig", newline="") as fh:
        key = {row["item"]: row for row in csv.DictReader(fh)}
    # The reviewer sides with the dataset on every item of the first label type and sees
    # support for both labels on the second; the last item is left open.
    for row in rows[:-1]:
        if row["label_type"] == "first":
            row |= {"fits": "A" if key[row["item"]]["a_is_truth"] == "1" else "B", "cause": "none"}
        else:
            row |= {"fits": "both", "cause": "boundary", "conditions": "dark", "note": "黄昏"}
    run.write_sheet(rows)
    with pytest.raises(SystemExit, match="item 012: not filled in"):
        script.main(run.report_command)
    # A check on the way says whether the rows so far can be counted, and nothing else.
    capsys.readouterr()
    script.main([*run.report_command, "--check"])
    assert capsys.readouterr().out == "11 of 12 items answered, no problem found\n"
    assert not (tmp_path / "written").exists()
    script.main([*run.report_command, "--partial"])
    assert "11 of 12 items answered" in capsys.readouterr().out
    written = (tmp_path / "written" / "error_analysis.json").read_text()
    record = json.loads(written)
    first, second = record["label_types"]["first"], record["label_types"]["second"]
    assert first["outcomes"][DATASET_ONLY]["items"] == first["judged"] == 6
    # Every item of the first label type was answered, so its estimate is given; the second
    # has one open and gets counts only.
    assert first["outcomes"][DATASET_ONLY]["weighted_share"] == pytest.approx(1.0)
    assert second["outcomes"][BOTH_FIT]["items"] == second["judged"] == 5
    assert second["outcomes"][BOTH_FIT]["weighted_share"] is None
    assert second["conditions"]["dark"][BOTH_FIT] == 5
    assert record["with_note"] == 5 and record["sample"]["protocol_sha256"]
    text = (tmp_path / "written" / "error_analysis.md").read_text()
    assert "Encoder `open_clip:m/p@squash`, prompt set `v9`, role `dev`" in text
    assert "11 of the 12 items drawn are answered" in text
    # Neither the report nor the record holds a note or an image id.
    for content in (text, written):
        assert "黄昏" not in content and "\\u9ec4" not in content and "img-" not in content

    assert record["reviewer"]["kind"] == "person" and record["reviewer"]["model"] is None
    assert "A person's review" in text and "cells_changed_before_counting" not in record

    # Cells of a person's sheet that were changed before counting are counted and
    # mentioned, and the report says whether one of them touches a choice of a label.
    changes = tmp_path / "changes.csv"
    changes.write_text(
        "item,cell,as_written,counted_as,why\n"
        "003,fits,None,neither,not a word\n003,cause,Boudary,boundary,slip\n"
        "007,fits,Unsure,unclear,not a word\n"
    )
    script.main([*run.report_command, "--partial", "--changes", str(changes)])
    record = json.loads((tmp_path / "written" / "error_analysis.json").read_text())
    assert record["cells_changed_before_counting"] == 3
    assert record["changes_to_or_from_one_label"] == 0
    text = (tmp_path / "written" / "error_analysis.md").read_text()
    assert "3 cells in 2 rows of the sheet were outside the vocabulary" in text
    assert "no change touches an answer that named one of the two labels" in text
    with changes.open("a") as handle:
        handle.write("009,fits,a,A,lower case\n")
    script.main([*run.report_command, "--partial", "--changes", str(changes)])
    text = (tmp_path / "written" / "error_analysis.md").read_text()
    assert "1 of them touch an answer that named one of the two labels" in text

    # The same sheet with the record of a model run next to it is a model's sheet, whatever
    # the caller says; the record has to be of this protocol and of this very sheet.
    run_record = run.out / rater.RUN_NAME

    def model_run(**changes: object) -> None:
        described = {
            "model": "some-model",
            "protocol_sha256": protocol.digest(run.config),
            "sheet_sha256": rater.sheet_digest(run.out),
        } | changes
        run_record.write_text(json.dumps(described))

    model_run(protocol_sha256="0")
    with pytest.raises(SystemExit, match="asked under another protocol"):
        script.main([*run.report_command, "--partial"])
    model_run(sheet_sha256="0")
    with pytest.raises(SystemExit, match="not the record of the sheet next to it"):
        script.main([*run.report_command, "--partial"])
    model_run(answered_after_a_rejected_reply=2)
    with pytest.raises(SystemExit, match="--changes is for a person's sheet"):
        script.main([*run.report_command, "--partial", "--changes", str(changes)])
    script.main([*run.report_command, "--partial"])
    record = json.loads((tmp_path / "written" / "error_analysis.json").read_text())
    assert record["reviewer"] == {
        "kind": "model",
        "model": "some-model",
        "tool": None,
        "answered_after_a_rejected_reply": 2,
    }
    assert "cells_changed_before_counting" not in record
    text = (tmp_path / "written" / "error_analysis.md").read_text()
    assert text.startswith("# A model's review of disagreements")
    assert "asks a second model, `some-model`, which" in text and "not a person's review" in text
    assert "for 2 items a reply was rejected" in text
    run_record.unlink()
    capsys.readouterr()

    # A header-only sheet is not an empty review; it is no sheet.
    saved = (run.out / "review.csv").read_bytes()
    (run.out / "review.csv").write_text("item,fits\r\n", encoding="utf-8-sig")
    with pytest.raises(SystemExit, match="the header is"):
        script.main([*run.report_command, "--check"])
    # A sheet saved in another encoding is named as such, not counted as garbage.
    (run.out / "review.csv").write_bytes(saved.decode("utf-8-sig").encode("gbk"))
    with pytest.raises(SystemExit, match="is not UTF-8: save it as 'CSV UTF-8"):
        script.main([*run.report_command, "--partial"])
    (run.out / "review.csv").write_bytes(saved)

    # The answers allowed were fixed before the images were seen: any change is refused.
    run.config.write_text(run.config.read_text() + "# a remark\n")
    with pytest.raises(SystemExit, match="changed after the sample was drawn under it"):
        script.main([*run.report_command, "--partial"])
