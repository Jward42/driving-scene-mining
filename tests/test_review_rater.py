import json
from pathlib import Path

import pytest

from dsm.review import protocol as review_protocol
from dsm.review import rater, tally
from dsm.review.sample import SHEET_COLUMNS, Item

PROTOCOL = review_protocol.load(Path("configs/error_analysis.yaml"))
WEATHER = ["clear", "overcast", "partly cloudy", "rainy", "snowy", "foggy"]


def answer(**changes: object) -> dict[str, object]:
    return {
        "fits": "A",
        "cause": "boundary",
        "conditions": ["dark", "glare"],
        "note": "",
        "caption_item": 7,
        **changes,
    }


def test_prompt_shows_what_the_person_saw_and_not_the_item_number() -> None:
    text = rater.prompt("weather", "snowy", "clear", PROTOCOL, WEATHER)
    assert "label A is `snowy` and label B is `clear`" in text
    assert "clear, overcast, partly cloudy, rainy, snowy, foggy" in text
    for words in (PROTOCOL.fits, PROTOCOL.causes, PROTOCOL.conditions):
        for word, meaning in words.items():
            assert f"`{word}`: {' '.join(meaning.split())}" in text
    # The number is in the picture only; the same text serves every item of a pair.
    assert text == rater.prompt("weather", "snowy", "clear", PROTOCOL, WEATHER)
    assert "007" not in text and " 7 " not in text


def test_schema_allows_the_vocabulary_and_a_word_for_no_cause() -> None:
    schema = rater.answer_schema(PROTOCOL)
    properties = schema["properties"]
    assert properties["fits"]["enum"] == list(PROTOCOL.fits)
    assert properties["cause"]["enum"] == [*PROTOCOL.causes, rater.NOT_GIVEN]
    assert "" not in properties["cause"]["enum"]
    assert properties["conditions"]["items"]["enum"] == list(PROTOCOL.conditions)
    assert set(schema["required"]) == set(properties)


def test_extract_finds_the_object_in_a_wrapped_reply() -> None:
    assert rater.extract('{"fits": "A"}') == {"fits": "A"}
    assert rater.extract('Here it is:\n```json\n{"fits": "B"}\n```\n') == {"fits": "B"}
    with pytest.raises(ValueError, match="no JSON object"):
        rater.extract("I cannot open the image.")
    with pytest.raises(ValueError):
        rater.extract("{not json}")


def test_an_answer_that_follows_the_rules_has_no_problem() -> None:
    assert rater.problems(answer(), PROTOCOL, 7) == []
    unclear = answer(fits="unclear", cause=rater.NOT_GIVEN, conditions=[])
    assert rater.problems(unclear, PROTOCOL, 7) == []
    other = answer(cause="other", conditions=["other"], note="haze")
    assert rater.problems(other, PROTOCOL, 7) == []


@pytest.mark.parametrize(
    ("changes", "problem"),
    [
        ({"caption_item": 8}, "read item 8 from the picture, not 7"),
        ({"caption_item": None}, "read item None from the picture"),
        # True equals 1 in Python; it is not an item number.
        ({"caption_item": True}, "read item True from the picture"),
        ({"caption_item": "7"}, "read item '7' from the picture"),
        ({"fits": ["A"]}, "fits is ['A']"),
        ({"cause": None}, "cause is None"),
        ({"conditions": [["dark"]]}, "conditions are [['dark']]"),
        # A note that is not there is not an empty note, and None is not the text "None".
        ({"note": None}, "note is None, not a text"),
        ({"cause": "other", "note": None}, "'other' needs a note"),
        ({"cause": "other", "note": " ; , "}, "'other' needs a note"),
        ({"fits": "C"}, "fits is 'C'"),
        ({"cause": "weather"}, "cause is 'weather'"),
        ({"cause": rater.NOT_GIVEN}, "needs a cause"),
        ({"conditions": ["fog"]}, "conditions are ['fog']"),
        ({"conditions": "dark"}, "conditions are 'dark'"),
        ({"conditions": ["dark", "dark"]}, "given twice"),
        ({"cause": "quality", "conditions": []}, "'quality' needs a condition"),
        ({"cause": "other"}, "'other' needs a note"),
        ({"conditions": ["other"], "note": "  "}, "'other' needs a note"),
    ],
)
def test_an_answer_outside_the_rules_is_refused(changes: dict[str, object], problem: str) -> None:
    found = rater.problems(answer(**changes), PROTOCOL, 7)
    assert any(problem in line for line in found), found


def test_an_accepted_answer_becomes_a_row_the_counting_code_reads() -> None:
    item = Item(
        number=7,
        image_id="x",
        label_type="weather",
        truth="snowy",
        predicted="clear",
        confidence=0.5,
        a_is_truth=True,
        stratum_errors=4,
        stratum_sampled=2,
    )
    given = answer(cause="other", conditions=["other", "dark"], note=" snow; at the kerb, only ")
    assert rater.problems(given, PROTOCOL, 7) == []
    cells = rater.sheet_cells(given)
    assert cells == {
        "fits": "A",
        "cause": "other",
        "conditions": "other;dark",
        "note": "snow at the kerb only",
    }
    row = {"item": "007", "label_type": "weather", "label_a": "snowy", "label_b": "clear", **cells}
    assert set(row) == set(SHEET_COLUMNS)
    (judged,) = tally.read_sheet([row], [item], PROTOCOL)
    assert (judged.outcome, judged.cause, judged.conditions) == (
        review_protocol.DATASET_ONLY,
        "other",
        ("dark", "other"),
    )
    # No cause from the model is an empty cell, as a person leaves it.
    unclear = rater.sheet_cells(answer(fits="unclear", cause=rater.NOT_GIVEN, conditions=[]))
    assert (unclear["cause"], unclear["conditions"]) == ("", "")


def test_an_answer_without_one_of_its_fields_is_refused() -> None:
    for field in ("fits", "cause", "conditions", "note", "caption_item"):
        given = answer()
        del given[field]
        assert rater.problems(given, PROTOCOL, 7), field


def test_two_items_are_asked_with_the_same_text_unless_what_was_shown_differs() -> None:
    # The item number, the image and the key are no argument of the prompt: two items that
    # show the same pair of labels cannot be told apart by their text, in either order.
    classes = ["clear", "snowy"]
    one = rater.prompt("weather", "snowy", "clear", PROTOCOL, classes)
    other = rater.prompt("weather", "clear", "snowy", PROTOCOL, classes)
    assert one != other
    assert one.replace("label A is `snowy` and label B is `clear`", "") == other.replace(
        "label A is `clear` and label B is `snowy`", ""
    )
    for word in ("dataset's", "model's", "ground truth", "predicted", "confidence"):
        assert word not in one


def test_a_sheet_is_a_models_only_with_the_record_of_its_own_run(tmp_path: Path) -> None:
    (tmp_path / rater.SHEET_NAME).write_text("item,fits\n1,A\n", encoding="utf-8")
    # No record next to it: a person's sheet.
    assert rater.load_run(tmp_path, "digest") is None

    def write(**changes: object) -> None:
        record = {
            "model": "some-model",
            "protocol_sha256": "digest",
            "sheet_sha256": rater.sheet_digest(tmp_path),
        } | changes
        (tmp_path / rater.RUN_NAME).write_text(json.dumps(record), encoding="utf-8")

    write()
    run = rater.load_run(tmp_path, "digest")
    assert run is not None and run["model"] == "some-model"
    with pytest.raises(ValueError, match="another protocol"):
        rater.load_run(tmp_path, "another digest")
    write(model="")
    with pytest.raises(ValueError, match="does not name a model"):
        rater.load_run(tmp_path, "digest")
    # A record copied next to another sheet, or a sheet edited after the run.
    write()
    (tmp_path / rater.SHEET_NAME).write_text("item,fits\n1,B\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not the record of the sheet next to it"):
        rater.load_run(tmp_path, "digest")
    write(sheet_sha256=None)
    with pytest.raises(ValueError, match="not the record of the sheet next to it"):
        rater.load_run(tmp_path, "digest")
