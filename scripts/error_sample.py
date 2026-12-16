"""Draw the label disagreements of one role that a person will review, and lay them out.

Run by hand, once, after the role was evaluated; it reads the table of labels that
`scripts/final_eval.py --predictions` wrote. Everything it writes is derived from the
role's labels or is a copy of a dataset image, and goes to two directories outside the
repository's tracked files. The reviewer is given the first one only:

    <out-dir>/review.csv    the sheet to fill in (item, the two labels, empty answers)
    <out-dir>/review.html   the vocabulary and every picture on one page
    <out-dir>/images/       one captioned picture per item
    <key-dir>/key.csv       which label was whose, the confidence, the group of an item
    <key-dir>/sample.json   what was sampled from what, by which code

The questions asked were fixed before the evaluation: the config has to be the file whose
digest the evaluation recorded.

    uv run python scripts/error_sample.py --out-dir local/error_analysis \
        --key-dir local/error_analysis_key
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

from dsm import runinfo
from dsm.data import splits
from dsm.label.prompts import LABEL_TYPES, scoreable_classes
from dsm.review import protocol as review_protocol
from dsm.review import sample as review_sample
from dsm.review import sheets


def write_csv(path: Path, columns: tuple[str, ...], rows: list[dict[str, str]]) -> None:
    # With a byte order mark, so that a spreadsheet program reads it as UTF-8.
    with open(path, "x", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(columns))
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", type=Path, default=Path("configs/error_analysis.yaml"))
    parser.add_argument("--evaluation", type=Path, help="default: reports/final_<role>.json")
    parser.add_argument("--predictions", type=Path, help="default: artifacts/final/<role>/...")
    parser.add_argument("--images-root", type=Path, default=Path("data/raw/bdd100k/images/100k"))
    parser.add_argument("--out-dir", type=Path, required=True, help="what the reviewer is given")
    parser.add_argument("--key-dir", type=Path, required=True, help="what the reviewer is not")
    args = parser.parse_args(argv)

    given = review_protocol.load(args.config)
    evaluation_path = args.evaluation or Path(f"reports/final_{given.role}.json")
    predictions_path = args.predictions or Path(f"artifacts/final/{given.role}/predictions.parquet")
    for path in (evaluation_path, predictions_path):
        if not path.is_file():
            raise SystemExit(f"{path} is missing: evaluate the {given.role} role first")
    # What is asked was fixed before any result existed: the evaluation took the digest
    # of this file, and an edit made since then is an edit made knowing the results.
    evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
    # The evaluation names its files as they were given to it, relative to the directory
    # it ran in; however the config is spelled here, it is looked up under that name.
    name = Path(os.path.relpath(args.config.resolve(), Path.cwd().resolve())).as_posix()
    recorded = evaluation["frozen"]["files"].get(name)
    if evaluation["role"] != given.role or recorded != review_protocol.digest(args.config):
        raise SystemExit(
            f"{args.config} is not the file whose digest {evaluation_path} recorded "
            f"before the {given.role} role was evaluated"
        )
    if args.key_dir.resolve() == args.out_dir.resolve() or (
        args.out_dir.resolve() in args.key_dir.resolve().parents
    ):
        raise SystemExit("the key must not lie inside what the reviewer is given")
    # A second draw would be a second sheet; the first one may be half filled in.
    for directory in (args.out_dir, args.key_dir):
        if directory.exists() and any(directory.iterdir()):
            raise SystemExit(f"{directory} is not empty: a sample was laid out there before")
    drawn = review_sample.draw(pq.read_table(predictions_path), LABEL_TYPES, given.sample)
    images_dir = args.images_root / splits.ROLE_TO_OFFICIAL[given.role]
    sources = {item.number: images_dir / f"{item.image_id}.jpg" for item in drawn.items}
    missing = [str(path) for path in sources.values() if not path.is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} images are missing, the first: {missing[0]}")

    (args.out_dir / "images").mkdir(parents=True, exist_ok=True)
    args.key_dir.mkdir(parents=True, exist_ok=True)
    for item in drawn.items:
        with Image.open(sources[item.number]) as image:
            sheets.captioned(image, sheets.caption(item)).save(
                args.out_dir / "images" / sheets.file_name(item), quality=95
            )
    write_csv(
        args.out_dir / "review.csv",
        review_sample.SHEET_COLUMNS,
        review_sample.sheet_rows(drawn.items),
    )
    write_csv(
        args.key_dir / "key.csv", review_sample.KEY_COLUMNS, review_sample.key_rows(drawn.items)
    )
    classes = {t: list(scoreable_classes(t)) for t in LABEL_TYPES}
    (args.out_dir / "review.html").write_text(
        sheets.gallery(drawn.items, given, "images", classes), encoding="utf-8"
    )
    info = runinfo.collect()
    record = {
        "role": given.role,
        "utc": info["utc"],
        "git_commit": info["git_commit"],
        "git_dirty": info["git_dirty"],
        "protocol_sha256": review_protocol.digest(args.config),
        "predictions_sha256": hashlib.sha256(predictions_path.read_bytes()).hexdigest(),
        "sample": given.sample.model_dump(),
        "defined": drawn.defined,
        "errors": drawn.errors,
        "drawn": {t: sum(item.label_type == t for item in drawn.items) for t in LABEL_TYPES},
    }
    (args.key_dir / "sample.json").write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        f"{given.role}: {len(drawn.items)} items of "
        f"{sum(sum(e.values()) for e in drawn.errors.values()):,} disagreements -> {args.out_dir}"
    )


if __name__ == "__main__":
    main()
