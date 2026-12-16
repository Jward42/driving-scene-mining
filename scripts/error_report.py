"""Turn a filled review sheet into the report of the review: counts only.

Reads the sheet the reviewer filled in, and the key and the sample record that
`scripts/error_sample.py` wrote, and the config the sample was drawn under. Refuses a
sheet with an answer outside the vocabulary, listing every problem, and a config that
changed since the sample was drawn.

    uv run python scripts/error_report.py --review-dir local/error_analysis \
        --key-dir local/error_analysis_key --check
    uv run python scripts/error_report.py --review-dir local/error_analysis \
        --key-dir local/error_analysis_key

A sheet that a model answered (`scripts/model_review.py`) is counted the same way and
reported as a model's. Which of the two a sheet is, is read from its directory: the record
of the model run lies next to a model's sheet and names it by digest. `--changes` names a
list of cells of a person's sheet that were brought into the vocabulary before counting,
which the report then mentions.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import yaml

from dsm.embed.spec import ModelSpec
from dsm.review import protocol as review_protocol
from dsm.review import rater, report, tally
from dsm.review.sample import SHEET_COLUMNS, items_from_key


def read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as error:
        # A spreadsheet program that saved the sheet in the machine's own encoding.
        raise SystemExit(
            f"{path} is not UTF-8: save it as 'CSV UTF-8 (comma delimited)' and run again"
        ) from error


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", type=Path, default=Path("configs/error_analysis.yaml"))
    parser.add_argument("--encoder", type=Path, default=Path("configs/embed.yaml"))
    parser.add_argument("--labeling", type=Path, default=Path("configs/labeling.yaml"))
    parser.add_argument("--review-dir", type=Path, required=True)
    parser.add_argument("--key-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, default=Path("reports/error_analysis.md"))
    parser.add_argument("--metrics", type=Path, default=Path("reports/error_analysis.json"))
    parser.add_argument(
        "--changes",
        type=Path,
        help="CSV (item, cell, as_written, counted_as, why) of cells changed before counting",
    )
    parser.add_argument(
        "--partial",
        action="store_true",
        help="count the rows filled in so far; the report says how many were answered",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="only say whether the sheet can be counted; write nothing and show no result",
    )
    args = parser.parse_args(argv)

    given = review_protocol.load(args.config)
    sample = json.loads((args.key_dir / "sample.json").read_text(encoding="utf-8"))
    # The answers allowed are part of what was fixed before the images were seen.
    if review_protocol.digest(args.config) != sample["protocol_sha256"]:
        raise SystemExit(f"{args.config} changed after the sample was drawn under it")
    if sample["role"] != given.role:
        raise SystemExit(f"the sample is of the {sample['role']} role, not of {given.role}")
    key = tally.parse_csv(read_text(args.key_dir / "key.csv"))
    items = items_from_key(key)
    sheet_path = args.review_dir / "review.csv"
    try:
        rows = tally.parse_csv(read_text(sheet_path), header=SHEET_COLUMNS)
        judged = tally.read_sheet(rows, items, given, allow_unfilled=args.partial or args.check)
    except tally.SheetError as error:
        raise SystemExit(f"{sheet_path}: {error}") from error
    if args.check:
        # Seeing what the answers add up to half-way could colour the answers still to come.
        print(f"{len(judged)} of {len(items)} items answered, no problem found")
        return

    spec = ModelSpec(**yaml.safe_load(args.encoder.read_text(encoding="utf-8"))["selected"])
    version = yaml.safe_load(args.labeling.read_text(encoding="utf-8"))["frozen_prompts"]
    record = report.summarise(
        judged, given, errors=sample["errors"], defined=sample["defined"], drawn=sample["drawn"]
    )
    record["sample"] = {
        key: sample[key]
        for key in ("git_commit", "protocol_sha256", "predictions_sha256", "sample", "utc")
    }
    record["sheet_sha256"] = hashlib.sha256(sheet_path.read_bytes()).hexdigest()
    try:
        run = rater.load_run(args.review_dir, sample["protocol_sha256"])
    except ValueError as error:
        raise SystemExit(str(error)) from error
    reviewer = report.Reviewer()
    if run is not None:
        if args.changes is not None:
            raise SystemExit("--changes is for a person's sheet; this one is a model's")
        reviewer = report.Reviewer(
            model=run["model"],
            tool=run.get("tool"),
            retried=run.get("answered_after_a_rejected_reply"),
        )
    record["reviewer"] = reviewer.record()
    notes = []
    if args.changes is not None:
        with args.changes.open(encoding="utf-8", newline="") as handle:
            changed = list(csv.DictReader(handle))
        record["cells_changed_before_counting"] = len(changed)
        # An answer to "which label fits" that named one of the two labels, before or after.
        one_label = {"A", "B"}
        moved = sum(
            1
            for row in changed
            if row["cell"] == "fits"
            and {row["as_written"].strip(), row["counted_as"].strip()} & one_label
        )
        record["changes_to_or_from_one_label"] = moved
        notes.append(
            f"{len(changed)} cells in {len({row['item'] for row in changed})} rows of the "
            "sheet were outside the vocabulary as the reviewer wrote them (a word the sheet "
            "does not have, a typing slip, a reason without the detail it needs) and were "
            "brought into it before counting. The list is kept with the sheet; "
            + (
                "no change touches an answer that named one of the two labels."
                if moved == 0
                else f"{moved} of them touch an answer that named one of the two labels."
            )
        )
    text = report.render(
        record,
        given,
        model_id=spec.model_id,
        prompts=version,
        provenance=[
            f"The sample was drawn at commit `{sample['git_commit']}` from the table of labels "
            f"of the one evaluation of the role (SHA-256 `{sample['predictions_sha256'][:12]}…`); "
            f"the sheet counted here has SHA-256 `{record['sheet_sha256'][:12]}…`."
        ],
        notes=notes,
        reviewer=reviewer,
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(text, encoding="utf-8")
    args.metrics.write_text(
        json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"{len(judged)} of {len(items)} items answered -> {args.report}")


if __name__ == "__main__":
    main()
