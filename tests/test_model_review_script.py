"""scripts/model_review.py with a stand-in for the model: what is stored, kept and refused."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pytest

from dsm.review import protocol as review_protocol
from dsm.review import rater
from dsm.review.sample import SHEET_COLUMNS
from tests.test_tuning import load_script

CONFIG = Path("configs/error_analysis.yaml")
ROWS = [("001", "weather", "snowy", "clear"), ("002", "weather", "clear", "rainy")]


@pytest.fixture
def run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """A sheet of two items with a person's answer in it, and a model that always says B."""
    script = load_script("model_review")
    review = tmp_path / "review"
    (review / "images").mkdir(parents=True)
    with (review / rater.SHEET_NAME).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(SHEET_COLUMNS)
        for number, *shown in ROWS:
            writer.writerow([number, *shown, "A", "none", "", "the person's note"])
            (review / "images" / f"item_{number}.jpg").write_bytes(b"picture " + number.encode())
    calls: list[str] = []

    def ask(command: list[str], text: str, picture: Path, timeout: float) -> dict[str, Any]:
        calls.append(picture.name)
        reply = {
            "fits": "B",
            "cause": "boundary",
            "conditions": [],
            "note": "",
            "caption_item": int(picture.stem.removeprefix("item_")),
        }
        return {"response": json.dumps(reply)}

    monkeypatch.setattr(script, "ask", ask)
    monkeypatch.setattr(script, "TOOL", "echo")  # asked only for its version
    monkeypatch.setattr(script.time, "sleep", lambda seconds: None)

    def main(model: str = "model-one", out: Path | None = None, *more: str) -> None:
        target = out or tmp_path / "out"
        script.main(
            ["--review-dir", str(review), "--out", str(target), "--model", model, "--jobs", "1"]
            + list(more)
        )

    return script, main, review, tmp_path / "out", calls


def sheet(directory: Path) -> list[dict[str, str]]:
    with (directory / rater.SHEET_NAME).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_a_run_writes_a_sheet_of_its_own_answers_and_a_record_that_names_it(run: Any) -> None:
    _, main, review, out, calls = run
    main()

    assert sorted(calls) == ["item_001.jpg", "item_002.jpg"]
    rows = sheet(out)
    # What was shown is carried over; the person's answers and notes are not.
    assert [(r["item"], r["label_a"], r["label_b"]) for r in rows] == [
        ("001", "snowy", "clear"),
        ("002", "clear", "rainy"),
    ]
    assert {r["fits"] for r in rows} == {"B"} and {r["note"] for r in rows} == {""}
    record = rater.load_run(out, review_protocol.digest(CONFIG))
    assert record is not None
    assert (record["model"], record["answered"], record["items"]) == ("model-one", 2, 2)
    assert record["answered_after_a_rejected_reply"] == 0
    # The person's sheet is as it was.
    assert {r["fits"] for r in sheet(review)} == {"A"}


def test_a_second_run_keeps_what_is_stored_and_asks_nothing(run: Any) -> None:
    _, main, _, out, calls = run
    main()
    before = (out / rater.SHEET_NAME).read_bytes()
    calls.clear()

    main()

    assert calls == [] and (out / rater.SHEET_NAME).read_bytes() == before


def test_answers_of_another_model_do_not_go_into_the_sheet(run: Any) -> None:
    _, main, _, out, _ = run
    main()

    # The whole run is another model's.
    with pytest.raises(SystemExit, match="another model"):
        main("model-two")
    # The record of the inputs is of this model, and one stored answer is not.
    stored = out / "answers" / "item_002.json"
    answer = json.loads(stored.read_text())
    stored.write_text(json.dumps(answer | {"model": "model-two"}))
    with pytest.raises(SystemExit, match="item_002.json was stored for another model"):
        main()
    # Also when only the sheet is rebuilt for one item.
    with pytest.raises(SystemExit, match="stored for another model"):
        main("model-one", None, "--only", "1")


def test_an_answer_to_another_prompt_or_item_is_refused(run: Any) -> None:
    _, main, _, out, _ = run
    main()
    stored = out / "answers" / "item_001.json"
    answer = json.loads(stored.read_text())

    stored.write_text(json.dumps(answer | {"prompt_sha256": "0" * 64}))
    with pytest.raises(SystemExit, match="another prompt_sha256"):
        main()
    stored.write_text(json.dumps(answer | {"item": 2}))
    with pytest.raises(SystemExit, match="another item"):
        main()
    stored.write_text(json.dumps(answer | {"answer": answer["answer"] | {"note": None}}))
    with pytest.raises(SystemExit, match="not an acceptable answer"):
        main()


def test_other_pictures_or_another_sheet_do_not_continue_a_run(run: Any) -> None:
    _, main, review, _, _ = run
    main()

    (review / "images" / "item_001.jpg").write_bytes(b"another picture")
    with pytest.raises(SystemExit, match="another pictures_sha256"):
        main()


def test_the_sheet_to_answer_is_never_the_sheet_written(run: Any) -> None:
    _, main, review, _, calls = run

    with pytest.raises(SystemExit, match="would be overwritten"):
        main("model-one", review)

    assert calls == [] and {r["fits"] for r in sheet(review)} == {"A"}


def test_a_reply_outside_the_rules_is_asked_again_and_counted(
    run: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    script, main, _, out, _ = run
    replies = iter(
        [
            {"response": "no JSON here"},
            {"response": json.dumps({"fits": "B", "cause": "boundary", "conditions": [],
                                     "note": "", "caption_item": 2})},  # the wrong picture
        ]
    )  # fmt: skip
    good = script.ask

    def ask(command: list[str], text: str, picture: Path, timeout: float) -> dict[str, Any]:
        if picture.name == "item_001.jpg":
            try:
                return next(replies)
            except StopIteration:
                pass
        return good(command, text, picture, timeout)

    monkeypatch.setattr(script, "ask", ask)
    main()

    stored = json.loads((out / "answers" / "item_001.json").read_text())
    assert stored["attempts"] == 3 and len(stored["failed_attempts"]) == 2
    assert json.loads((out / rater.RUN_NAME).read_text())["answered_after_a_rejected_reply"] == 1
