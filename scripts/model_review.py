"""Have a vision-language model answer the review sheet, one item per call.

A second reviewer for `scripts/error_sample.py`'s sample: the model is asked the questions
of `configs/error_analysis.yaml` about every item (`dsm.review.rater`). It does not get the
key, the person's answers or the image's dataset id: every call runs in a directory of its
own that holds a copy of the captioned picture and nothing else, and only the columns of
the sheet that say what was shown are read.

The model is reached through the Antigravity command line (`agy`), signed in by whoever
runs this. The pictures are sent to the provider of the model; whether a dataset's licence
allows that has to be checked before this is run on it.

Every accepted answer is stored per item with the model's name and the digest of its
prompt, so a stopped run goes on where it stopped, and the sheet is rebuilt from the stored
answers without a call. A stored answer is used only if it is of this item, this model and
the prompt the item would be asked with now; the pictures and the shown columns of the
sheet are pinned by a record written when the run starts (`inputs.json`). Anything else
stops the run: answers of two models or two prompts do not go into one sheet.

The directory of the call holds only the picture, but the tool is not confined to it: it
runs with the rights of whoever started it. That the model did not read the key is a
property of what it was asked to do, not of a sandbox.

What the model's answers are worth is a separate question, answered by
`scripts/review_agreement.py` on the items a person reviewed too.

    uv run python scripts/model_review.py --review-dir local/error_analysis \
        --out local/error_analysis_model --model gemini-4-neon-high
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from dsm.label.prompts import LABEL_TYPES, scoreable_classes
from dsm.review import protocol as review_protocol
from dsm.review import rater
from dsm.review.sample import SHEET_COLUMNS

#: The columns that say what was shown; the others hold a reviewer's answers.
SHOWN = SHEET_COLUMNS[:4]
TOOL = "agy"


def ask(command: list[str], text: str, picture: Path, timeout: float) -> dict[str, Any]:
    """One call in an empty directory that holds the picture; the tool's JSON envelope."""
    with tempfile.TemporaryDirectory(prefix="review-") as work:
        shutil.copyfile(picture, Path(work) / "image.jpg")
        done = subprocess.run(  # noqa: S603 - the command is built here, not taken from input
            [*command, text], cwd=work, capture_output=True, text=True, timeout=timeout, check=False
        )
    if done.returncode != 0:
        raise RuntimeError(f"exit {done.returncode}: {done.stderr.strip()[-300:]}")
    envelope = json.loads(done.stdout)
    if not isinstance(envelope, dict):
        raise ValueError("the tool did not print a JSON object")
    return envelope


def prompt_of(
    row: dict[str, str], given: review_protocol.Protocol, classes: dict[str, list[str]]
) -> str:
    return rater.prompt(
        row["label_type"], row["label_a"], row["label_b"], given, classes[row["label_type"]]
    )


def stored_answer(
    out: Path, number: int, model: str, text: str, given: review_protocol.Protocol
) -> dict[str, Any] | None:
    """The stored answer of an item, if there is one; an error if it is not this run's.

    An answer stored under another model's name, for another prompt or for another item, or
    one that the rules of an answer no longer accept, would stand in the sheet as something
    it is not.
    """
    target = out / "answers" / f"item_{number:03d}.json"
    if not target.exists():
        return None
    record = json.loads(target.read_text(encoding="utf-8"))
    expected = {
        "item": number,
        "model": model,
        "prompt_sha256": hashlib.sha256(text.encode()).hexdigest(),
    }
    differs = [name for name, value in expected.items() if record.get(name) != value]
    if differs:
        raise SystemExit(
            f"{target} was stored for another {', '.join(differs)}; it cannot go into this "
            "sheet. Use another --out, or remove the answers that are not of this run."
        )
    wrong = rater.problems(record["answer"], given, number)
    if wrong:
        raise SystemExit(f"{target} is not an acceptable answer: {'; '.join(wrong)}")
    return dict(record)


def rate(
    row: dict[str, str],
    args: argparse.Namespace,
    given: review_protocol.Protocol,
    classes: dict[str, list[str]],
    command: list[str],
) -> str:
    """Answer one item unless its answer is stored; "kept", "new" or "failed"."""
    number = int(row["item"])
    target = args.out / "answers" / f"item_{number:03d}.json"
    text = prompt_of(row, given, classes)
    if stored_answer(args.out, number, args.model, text, given) is not None:
        return "kept"
    picture = args.review_dir / "images" / f"item_{number:03d}.jpg"
    failed: list[str] = []
    for attempt in range(1, args.tries + 1):
        try:
            envelope = ask(command, text, picture, args.timeout)
            answer = rater.extract(str(envelope.get("response", "")))
            wrong = rater.problems(answer, given, number)
            if wrong:
                raise ValueError("; ".join(wrong))
        except Exception as error:  # noqa: BLE001 - every failure is recorded and tried again
            failed.append(f"attempt {attempt}: {type(error).__name__}: {error}"[:400])
            time.sleep(5 * attempt)
            continue
        record = {
            "item": number,
            "answer": answer,
            "attempts": attempt,
            "failed_attempts": failed,
            "model": args.model,
            "prompt_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "duration_seconds": envelope.get("duration_seconds"),
            "usage": envelope.get("usage"),
            "num_turns": envelope.get("num_turns"),
        }
        partial = target.with_suffix(".partial")
        partial.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        partial.replace(target)
        return "new"
    (args.out / "failures").mkdir(exist_ok=True)
    (args.out / "failures" / f"item_{number:03d}.txt").write_text(
        "\n".join(failed) + "\n", encoding="utf-8"
    )
    return "failed"


def write_sheet(
    rows: list[dict[str, str]],
    args: argparse.Namespace,
    given: review_protocol.Protocol,
    classes: dict[str, list[str]],
) -> tuple[int, int]:
    """The stored answers as a sheet with the columns of the person's sheet.

    Returns how many items are answered and how many of those needed more than one call.
    """
    answered = retried = 0
    with (args.out / rater.SHEET_NAME).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SHEET_COLUMNS)
        writer.writeheader()
        for row in rows:
            cells = dict(row) | dict.fromkeys(SHEET_COLUMNS[4:], "")
            stored = stored_answer(
                args.out, int(row["item"]), args.model, prompt_of(row, given, classes), given
            )
            if stored is not None:
                cells |= rater.sheet_cells(stored["answer"])
                answered += 1
                retried += stored.get("attempts", 1) > 1
            writer.writerow(cells)
    return answered, retried


def pin_inputs(rows: list[dict[str, str]], args: argparse.Namespace, protocol_sha256: str) -> None:
    """Record what this run is asked about, or refuse to go on with something else.

    The record is written when a run starts in a directory that has none. Answers stored
    before this record existed are covered by it only from the run that wrote it on; their
    model and prompt are checked one by one either way.
    """
    pictures = hashlib.sha256()
    for row in rows:
        name = f"item_{int(row['item']):03d}.jpg"
        pictures.update(name.encode())
        pictures.update(hashlib.sha256((args.review_dir / "images" / name).read_bytes()).digest())
    inputs = {
        "model": args.model,
        "protocol_sha256": protocol_sha256,
        "shown_sha256": hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
        "pictures_sha256": pictures.hexdigest(),
    }
    path = args.out / "inputs.json"
    if path.exists():
        stored = json.loads(path.read_text(encoding="utf-8"))
        differs = [name for name, value in inputs.items() if stored.get(name) != value]
        if differs:
            raise SystemExit(
                f"{path}: this directory holds a run with another {', '.join(differs)}; "
                "use another --out"
            )
    else:
        path.write_text(json.dumps(inputs, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", type=Path, default=Path("configs/error_analysis.yaml"))
    parser.add_argument("--review-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", required=True, help="a model name the tool knows")
    parser.add_argument("--jobs", type=int, default=5)
    parser.add_argument("--tries", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--only", type=int, nargs="*", help="item numbers; default all")
    args = parser.parse_args(argv)

    given = review_protocol.load(args.config)
    classes = {t: list(scoreable_classes(t)) for t in LABEL_TYPES}
    args.review_dir, args.out = args.review_dir.resolve(), args.out.resolve()
    if args.out == args.review_dir:
        # The sheet written here has the name of the sheet read there.
        raise SystemExit("--out is the directory of the sheet to answer; it would be overwritten")
    (args.out / "answers").mkdir(parents=True, exist_ok=True)
    with (args.review_dir / rater.SHEET_NAME).open(encoding="utf-8-sig", newline="") as handle:
        rows = [{column: row[column] for column in SHOWN} for row in csv.DictReader(handle)]
    protocol_sha256 = review_protocol.digest(args.config)
    pin_inputs(rows, args, protocol_sha256)
    wanted = [row for row in rows if not args.only or int(row["item"]) in args.only]
    command = [
        TOOL, "--print-timeout", f"{int(args.timeout)}s", "--model", args.model,
        "--output-format", "json", "--json-schema", json.dumps(rater.answer_schema(given)), "-p",
    ]  # fmt: skip
    counts: dict[str, int] = {}
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        futures = [pool.submit(rate, row, args, given, classes, command) for row in wanted]
        for done, future in enumerate(concurrent.futures.as_completed(futures), start=1):
            counts[future.result()] = counts.get(future.result(), 0) + 1
            if done % 10 == 0 or done == len(futures):
                print(f"{done}/{len(futures)} {counts}", flush=True)
    answered, retried = write_sheet(rows, args, given, classes)
    version = subprocess.run(  # noqa: S603
        [TOOL, "--version"], capture_output=True, text=True, check=False
    ).stdout.strip()
    (args.out / rater.RUN_NAME).write_text(
        json.dumps(
            {
                "model": args.model,
                "tool": f"{TOOL} {version}",
                "protocol_sha256": protocol_sha256,
                "items": len(rows),
                "answered": answered,
                "answered_after_a_rejected_reply": retried,
                "sheet_sha256": rater.sheet_digest(args.out),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"{answered} of {len(rows)} items answered -> {args.out / rater.SHEET_NAME}")


if __name__ == "__main__":
    main()
