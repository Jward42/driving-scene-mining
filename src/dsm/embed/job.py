"""One batch job: unpack the image archive, then embed several roles, one after the other.

The job is what runs unattended on a machine that can be taken away at any moment. Every
step is one that can be repeated: unpacking leaves a finished directory alone, and an
extraction skips the shards it finds complete. Starting the job again after an interruption
is therefore the whole recovery procedure. Each start appends its own lines to a record,
so the record of a job that was interrupted shows more than one start.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from dsm.embed.spec import EmbedConfig
from dsm.locking import exclusive_lock

RECORD_NAME = "job.jsonl"


def embed_command(
    python: str, script: Path, config: EmbedConfig, role: str, passthrough: Sequence[str] = ()
) -> list[str]:
    """The command that embeds one role with the settings of ``config``."""
    encoder = config.encoder
    return [
        python,
        str(script),
        "--name",
        encoder.name,
        "--pretrained",
        encoder.pretrained,
        "--resize-mode",
        encoder.resize_mode,
        "--role",
        role,
        "--precision",
        config.precision,
        "--batch-size",
        str(config.batch_size),
        "--workers",
        str(config.workers),
        "--shard-size",
        str(config.shard_size),
        *passthrough,
    ]


def append(record: Path, line: Mapping[str, Any]) -> None:
    """Add one line to the record and force it to disk: the machine may stop right after.

    A machine that stopped in the middle of an earlier append left a line without its end.
    That piece is cut off first: it says nothing complete, and the next line written behind
    it would be joined to it and lost with it.
    """
    record.parent.mkdir(parents=True, exist_ok=True)
    with open(record, "ab+") as fh:
        fh.seek(0)
        written = fh.read()
        if written and not written.endswith(b"\n"):
            fh.truncate(written.rfind(b"\n") + 1)
        fh.write((json.dumps(line) + "\n").encode())
        fh.flush()
        os.fsync(fh.fileno())


def run_job(
    steps: Sequence[tuple[str, Callable[[], Mapping[str, Any] | None]]],
    record: Path,
    header: Mapping[str, Any],
    *,
    now: Callable[[], float] = time.perf_counter,
    utc: Callable[[], str] = lambda: dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
) -> float:
    """Run ``steps`` in order and record each; return the seconds the attempt took.

    A step that raises ends the attempt: its failure is recorded and raised again, the
    later steps do not run, and no ``end`` line is written. An attempt without an ``end``
    line is one that did not finish, whether it failed or the machine went away.
    """
    # Two jobs writing one record would mix their lines; the second one is refused.
    with exclusive_lock(record.with_name(record.name + ".lock")):
        started = now()
        append(record, {"event": "start", "utc": utc(), **header})
        for name, step in steps:
            began = now()
            try:
                detail = step()
            except BaseException as error:
                append(
                    record,
                    {
                        "event": "failed",
                        "utc": utc(),
                        "step": name,
                        "seconds": round(now() - began, 3),
                        "error": f"{type(error).__name__}: {error}",
                    },
                )
                raise
            append(
                record,
                {
                    "event": "step",
                    "utc": utc(),
                    "step": name,
                    "seconds": round(now() - began, 3),
                    **(detail or {}),
                },
            )
        seconds = now() - started
        append(record, {"event": "end", "utc": utc(), "seconds": round(seconds, 3)})
        return seconds


def attempts(record: Path) -> list[dict[str, Any]]:
    """The attempts a record holds: each with its lines and how it ended.

    An attempt is ``finished`` if it reached its end, has ``failed`` set if a step raised,
    and is otherwise one the machine went away under. A last line without its end is what
    such a machine leaves in the middle of a write, and is not read.
    """
    found: list[dict[str, Any]] = []
    text = record.read_text(encoding="utf-8")
    whole = text if text.endswith("\n") else text[: text.rfind("\n") + 1]
    for written in whole.splitlines():
        line = json.loads(written)
        if line["event"] == "start":
            found.append({"start": line, "steps": [], "finished": False, "failed": None})
        elif not found:
            raise ValueError(f"{record} does not begin with the start of an attempt")
        elif line["event"] == "step":
            found[-1]["steps"].append(line)
        elif line["event"] == "failed":
            found[-1]["failed"] = line
        elif line["event"] == "end":
            found[-1]["finished"] = True
            found[-1]["seconds"] = line["seconds"]
        else:
            raise ValueError(f"{record} holds a line of unknown kind {line['event']!r}")
    return found
