from pathlib import Path

import pytest

from dsm.review import agreement
from dsm.review import protocol as review_protocol
from dsm.review.protocol import BOTH_FIT, DATASET_ONLY, MODEL_ONLY, UNCLEAR
from dsm.review.sample import Item
from dsm.review.tally import Judged

PROTOCOL = review_protocol.load(Path("configs/error_analysis.yaml"))


def judged(
    number: int,
    outcome: str,
    cause: str | None = "none",
    conditions: tuple[str, ...] = (),
    label_type: str = "weather",
) -> Judged:
    item = Item(
        number=number,
        image_id=f"img-{number}",
        label_type=label_type,
        truth="x",
        predicted="y",
        confidence=0.5,
        a_is_truth=True,
        stratum_errors=10,
        stratum_sampled=5,
    )
    return Judged(item=item, outcome=outcome, cause=cause, conditions=conditions, note="secret")


def test_table_counts_by_both_answers() -> None:
    pairs = [("A", "A"), ("A", "B"), ("B", "B"), ("A", "A")]
    assert agreement.table(pairs, ["A", "B", "both"]) == {
        "A": {"A": 2, "B": 1, "both": 0},
        "B": {"A": 0, "B": 1, "both": 0},
        "both": {"A": 0, "B": 0, "both": 0},
    }


def test_kappa_of_a_hand_computed_example() -> None:
    # 20 + 15 of 50 agree: observed 0.7. The first says yes 25 times, the second 30:
    # chance 0.5 * 0.6 + 0.5 * 0.4 = 0.5. Kappa (0.7 - 0.5) / (1 - 0.5) = 0.4.
    pairs = [("y", "y")] * 20 + [("y", "n")] * 5 + [("n", "y")] * 10 + [("n", "n")] * 15
    assert agreement.kappa(pairs) == pytest.approx(0.4)


def test_kappa_at_its_landmarks() -> None:
    assert agreement.kappa([("a", "a"), ("b", "b"), ("c", "c")]) == pytest.approx(1.0)
    # Each answers half and half, independently of the other: chance and nothing more.
    assert agreement.kappa([("a", "a"), ("a", "b"), ("b", "a"), ("b", "b")]) == pytest.approx(0.0)
    assert agreement.kappa([("a", "b"), ("b", "a")]) == pytest.approx(-1.0)
    # The same share agreed is worth less when one answer dominates: 90% here is chance.
    lopsided = [("a", "a")] * 9 + [("a", "b")]
    assert agreement.kappa(lopsided) == pytest.approx(0.0)


def test_kappa_has_no_value_without_items_or_without_any_variation() -> None:
    assert agreement.kappa([]) is None
    assert agreement.kappa([("a", "a")] * 5) is None
    assert agreement.kappa_interval([]) is None
    assert agreement.kappa_interval([("a", "a")] * 5) is None


def test_interval_holds_the_estimate_and_repeats_under_a_seed() -> None:
    pairs = [("y", "y")] * 20 + [("y", "n")] * 5 + [("n", "y")] * 10 + [("n", "n")] * 15
    low, high = agreement.kappa_interval(pairs, resamples=500, seed=3)  # type: ignore[misc]
    assert low < 0.4 < high and 0.0 < low and high < 0.8
    assert agreement.kappa_interval(pairs, resamples=500, seed=3) == (low, high)
    assert agreement.kappa_interval(pairs, resamples=500, seed=4) != (low, high)


def test_interval_is_withheld_when_resamples_often_have_no_kappa() -> None:
    # One differing item in three: more than a third of the resamples leave it out.
    assert agreement.kappa_interval([("a", "a"), ("a", "a"), ("b", "b")], resamples=200) is None


def test_summarise_gives_counts_share_and_kappa() -> None:
    pairs = [("y", "y")] * 20 + [("y", "n")] * 5 + [("n", "y")] * 10 + [("n", "n")] * 15
    summary = agreement.summarise(pairs, ["y", "n"])
    assert (summary["items"], summary["agreed"], summary["share"]) == (50, 35, 0.7)
    assert summary["kappa"] == pytest.approx(0.4)
    assert summary["table"]["n"]["y"] == 10
    empty = agreement.summarise([], ["y", "n"])
    assert (empty["items"], empty["share"], empty["kappa"], empty["kappa_interval"]) == (
        0,
        None,
        None,
        None,
    )


def test_compare_looks_only_at_items_both_answered() -> None:
    first = [
        judged(1, DATASET_ONLY, "none", ("dark",)),
        judged(2, DATASET_ONLY, "boundary"),
        judged(3, MODEL_ONLY, "quality", ("dark", "blur")),
        judged(4, UNCLEAR, None),
        judged(5, DATASET_ONLY, label_type="scene"),
    ]
    second = [
        judged(1, DATASET_ONLY, "boundary", ("dark", "glare")),
        judged(2, MODEL_ONLY, "boundary"),
        judged(3, BOTH_FIT, "quality", ("blur",)),
        judged(4, UNCLEAR, None),
        judged(6, MODEL_ONLY),  # the first reviewer did not get to it
        judged(5, DATASET_ONLY, label_type="scene"),
    ]
    record = agreement.compare(first, second, PROTOCOL)
    assert record["answered"] == {"first": 5, "second": 6, "both": 5}
    weather = record["label_types"]["weather"]
    assert (weather["fits"]["items"], weather["fits"]["agreed"]) == (4, 2)
    assert weather["fits"]["table"][MODEL_ONLY][BOTH_FIT] == 1
    # Items 1 and 2: each named one label; they named the same one on item 1 only.
    assert weather["both_chose_one_label"] == {"items": 2, "same_label": 1}
    assert (weather["cause"]["items"], weather["cause"]["agreed"]) == (4, 3)
    assert weather["cause"]["table"][agreement.NO_CAUSE][agreement.NO_CAUSE] == 1
    assert weather["conditions"]["dark"] == {"first": 2, "second": 1, "both": 1}
    assert weather["conditions"]["glare"] == {"first": 0, "second": 1, "both": 0}
    assert record["label_types"]["scene"]["fits"]["agreed"] == 1
    assert record["all"]["fits"]["items"] == 5 and record["all"]["fits"]["agreed"] == 3
    # Item 6 is the second reviewer's alone, and it is a weather item.
    assert record["only_second_by_label_type"] == {"weather": 1}
    text = agreement.render(record, PROTOCOL, first="a", second="b", role="test")
    assert "the items only the second answered are 1 `weather`." in text


def test_report_gives_counts_and_no_image_or_note() -> None:
    first = [judged(n, DATASET_ONLY if n % 2 else MODEL_ONLY) for n in range(1, 41)]
    second = [judged(n, DATASET_ONLY if n % 3 else MODEL_ONLY) for n in range(1, 41)]
    first.append(judged(50, DATASET_ONLY, label_type="scene"))
    second.append(judged(50, BOTH_FIT, label_type="scene"))
    record = agreement.compare(first, second, PROTOCOL)
    text = agreement.render(
        record, PROTOCOL, first="one person", second="a model, `m`", role="test"
    )
    assert "was answered by one person, and by a model, `m`." in text
    assert "first reviewer: 41; by the second: 41; by both: 41" in text
    # Odd numbers that are no multiple of 3 (13) and even multiples of 3 (6) get the same
    # answer from both: 19 of 40, 47.5%. The first reviewer says "dataset" 20 times, the
    # second 27 times, so chance gives (20 * 27 + 20 * 13) / 40^2 = 50%, and kappa is
    # (0.475 - 0.5) / (1 - 0.5) = -0.05. Worked out here, not taken from the record.
    assert "| weather | 40 | 19 | 48 | -0.05 (" in text
    low, high = record["label_types"]["weather"]["fits"]["kappa_interval"]
    assert f"-0.05 ({low:.2f} to {high:.2f}) |" in text and low < -0.05 < high
    # One item is not enough for a percentage, or to speak of agreement beyond chance.
    assert "| scene | 1 | 0 | too few items | too few items |" in text
    # Where the comparison was made, and where it was not.
    assert "the items both answered are 1 `scene`, 40 `weather`" in text
    assert "the items only the second answered are none." in text
    assert "| only the dataset's label fits | 13 | 7 | 1 | 0 | 0 | 21 |" in text
    assert "19 of 40 items (weather)" in text and "0 of 0 items (scene)" in text
    assert "img-" not in text and "secret" not in text
