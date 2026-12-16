"""Compare two answered review sheets of the same sample: how far the reviewers agree.

The first sheet is a person's, the second a model's (`scripts/model_review.py`). Which is
which is checked, not taken from the order of the arguments: the record of a model run
lies next to a model's sheet and nowhere else. Both are read with the rules of
`scripts/error_report.py` and joined with the same key; the items both answered are
compared (`dsm.review.agreement`). Counts only, no image and no note.

    uv run python scripts/review_agreement.py --first-dir local/error_analysis_person \
        --second-dir local/error_analysis_model --key-dir local/error_analysis_key
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dsm.review import agreement, rater, tally
from dsm.review import protocol as review_protocol
from dsm.review.sample import SHEET_COLUMNS, items_from_key


def read(directory: Path, items: list, given: review_protocol.Protocol) -> list[tally.Judged]:  # type: ignore[type-arg]
    path = directory / "review.csv"
    try:
        rows = tally.parse_csv(path.read_text(encoding="utf-8-sig"), header=SHEET_COLUMNS)
        return tally.read_sheet(rows, items, given, allow_unfilled=True)
    except tally.SheetError as error:
        raise SystemExit(f"{path}: {error}") from error


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", type=Path, default=Path("configs/error_analysis.yaml"))
    parser.add_argument("--first-dir", type=Path, required=True, help="the person's sheet")
    parser.add_argument("--second-dir", type=Path, required=True, help="the model's sheet")
    parser.add_argument("--key-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, default=Path("reports/error_analysis_agreement.md"))
    parser.add_argument(
        "--metrics", type=Path, default=Path("reports/error_analysis_agreement.json")
    )
    args = parser.parse_args(argv)

    given = review_protocol.load(args.config)
    sample = json.loads((args.key_dir / "sample.json").read_text(encoding="utf-8"))
    digest = review_protocol.digest(args.config)
    if digest != sample["protocol_sha256"]:
        raise SystemExit(f"{args.config} is not the protocol the sample was drawn under")
    if args.first_dir.resolve() == args.second_dir.resolve():
        raise SystemExit("the two sheets are one sheet; a sheet agrees with itself")
    try:
        if rater.load_run(args.first_dir, digest) is not None:
            raise SystemExit(f"{args.first_dir} holds a model's sheet, not a person's")
        run = rater.load_run(args.second_dir, digest)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    if run is None:
        raise SystemExit(f"{args.second_dir} holds no record of a model run")
    key = tally.parse_csv((args.key_dir / "key.csv").read_text(encoding="utf-8-sig"))
    items = items_from_key(key)
    first, second = read(args.first_dir, items, given), read(args.second_dir, items, given)

    record = agreement.compare(first, second, given)
    record["role"] = given.role
    record["second_reviewer"] = {"model": run["model"], "tool": run.get("tool")}
    record["sheets_sha256"] = {
        "first": rater.sheet_digest(args.first_dir),
        "second": rater.sheet_digest(args.second_dir),
    }
    text = agreement.render(
        record,
        given,
        first="one person",
        second=f"a model, `{run['model']}`"
        + (f" (reached through `{run['tool']}`)" if run.get("tool") else ""),
        role=given.role,
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(text, encoding="utf-8")
    args.metrics.write_text(
        json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"{record['answered']['both']} items answered by both -> {args.report}")


if __name__ == "__main__":
    main()
