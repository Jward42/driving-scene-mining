"""The batch job: its commands, and the record that shows whether an attempt finished."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import pytest

from dsm.embed import job
from dsm.embed.spec import EmbedConfig, ModelSpec
from dsm.locking import LockHeldError

CONFIG = EmbedConfig(
    encoder=ModelSpec(name="ViT-L-14-quickgelu", pretrained="openai", resize_mode="longest"),
    precision="fp16",
    batch_size=256,
    workers=8,
    shard_size=5000,
)


def clock() -> tuple[object, object]:
    ticks = itertools.count()
    stamps = (f"2026-01-01T00:00:{n:02d}+00:00" for n in itertools.count())
    return (lambda: float(next(ticks))), (lambda: next(stamps))


def test_the_command_of_a_role_carries_every_setting_of_the_config() -> None:
    command = job.embed_command(
        "python", Path("scripts/embed_images.py"), CONFIG, "dev", ["--limit", "64"]
    )
    assert command[:2] == ["python", "scripts/embed_images.py"]
    options = dict(zip(command[2::2], command[3::2], strict=True))
    assert options == {
        "--name": "ViT-L-14-quickgelu",
        "--pretrained": "openai",
        "--resize-mode": "longest",
        "--role": "dev",
        "--precision": "fp16",
        "--batch-size": "256",
        "--workers": "8",
        "--shard-size": "5000",
        "--limit": "64",
    }


def test_a_finished_attempt_records_every_step_and_its_end(tmp_path: Path) -> None:
    record = tmp_path / "out" / job.RECORD_NAME
    now, utc = clock()
    done: list[str] = []
    steps = [
        ("unpack", lambda: done.append("unpack") or {"outcome": "unpacked"}),
        ("embed dev", lambda: done.append("dev")),
    ]
    seconds = job.run_job(steps, record, {"config": {"workers": 8}}, now=now, utc=utc)  # type: ignore[arg-type]
    assert done == ["unpack", "dev"]
    lines = [json.loads(text) for text in record.read_text(encoding="utf-8").splitlines()]
    assert [line["event"] for line in lines] == ["start", "step", "step", "end"]
    assert lines[0]["config"] == {"workers": 8}
    assert lines[1] == {
        "event": "step",
        "utc": "2026-01-01T00:00:01+00:00",
        "step": "unpack",
        "seconds": 1.0,
        "outcome": "unpacked",
    }
    assert lines[2]["step"] == "embed dev" and "outcome" not in lines[2]
    assert lines[3]["seconds"] == seconds == 5.0
    (attempt,) = job.attempts(record)
    assert attempt["finished"] and attempt["failed"] is None and attempt["seconds"] == 5.0
    assert [step["step"] for step in attempt["steps"]] == ["unpack", "embed dev"]


def test_a_failing_step_ends_the_attempt_and_the_next_start_is_a_second_attempt(
    tmp_path: Path,
) -> None:
    record = tmp_path / job.RECORD_NAME
    now, utc = clock()
    ran: list[str] = []

    def interrupted() -> None:
        raise KeyboardInterrupt("the machine is going away")

    steps = [
        ("unpack", lambda: ran.append("unpack")),
        ("embed dev", interrupted),
        ("embed test", lambda: ran.append("test")),
    ]
    with pytest.raises(KeyboardInterrupt):
        job.run_job(steps, record, {}, now=now, utc=utc)  # type: ignore[arg-type]
    assert ran == ["unpack"]  # the step after the failure did not run
    (first,) = job.attempts(record)
    assert not first["finished"]
    assert first["failed"]["step"] == "embed dev"
    assert first["failed"]["error"] == "KeyboardInterrupt: the machine is going away"

    job.run_job([("embed dev", lambda: None)], record, {}, now=now, utc=utc)  # type: ignore[arg-type]
    first, second = job.attempts(record)
    assert not first["finished"] and second["finished"]


def test_a_record_that_stops_without_any_line_of_an_end_is_an_unfinished_attempt(
    tmp_path: Path,
) -> None:
    # What a machine that lost power leaves: a start, some steps, nothing else.
    record = tmp_path / job.RECORD_NAME
    job.append(record, {"event": "start", "utc": "t0"})
    job.append(record, {"event": "step", "utc": "t1", "step": "unpack", "seconds": 1.0})
    (attempt,) = job.attempts(record)
    assert not attempt["finished"] and attempt["failed"] is None and len(attempt["steps"]) == 1


def test_a_line_cut_off_by_a_stop_does_not_spoil_the_lines_after_it(tmp_path: Path) -> None:
    record = tmp_path / job.RECORD_NAME
    job.append(record, {"event": "start", "utc": "t0"})
    with open(record, "a", encoding="utf-8") as fh:
        fh.write('{"event": "step", "utc": "t1", "st')  # the machine stopped here
    # Read as it is, the piece is not there.
    (attempt,) = job.attempts(record)
    assert attempt["steps"] == []
    # The next attempt writes behind a clean end, not behind the piece.
    job.append(record, {"event": "start", "utc": "t2"})
    first, second = job.attempts(record)
    assert first["start"]["utc"] == "t0" and second["start"]["utc"] == "t2"
    assert record.read_text(encoding="utf-8").count("\n") == 2


def test_two_jobs_cannot_write_one_record(tmp_path: Path) -> None:
    record = tmp_path / job.RECORD_NAME

    def second_job() -> None:
        with pytest.raises(LockHeldError):
            job.run_job([], record, {})

    job.run_job([("the other job starts meanwhile", second_job)], record, {})
    (attempt,) = job.attempts(record)
    assert attempt["finished"]


def test_a_record_that_is_not_one_is_refused(tmp_path: Path) -> None:
    record = tmp_path / job.RECORD_NAME
    job.append(record, {"event": "step", "utc": "t", "step": "unpack", "seconds": 1.0})
    with pytest.raises(ValueError, match="does not begin with the start"):
        job.attempts(record)
    record.unlink()
    job.append(record, {"event": "start", "utc": "t"})
    job.append(record, {"event": "pause", "utc": "t"})
    with pytest.raises(ValueError, match="unknown kind 'pause'"):
        job.attempts(record)
