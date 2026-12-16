"""Write the record of the validation fold inside the training pool.

Usage:
    python scripts/make_folds.py --seed 20261214 --parts 10
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dsm.data import folds, splits


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--parts", type=int, required=True, help="one image in this many")
    parser.add_argument("--out", type=Path, default=folds.DEFAULT_RECORD_PATH)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; models were trained against it, so it stays")
    record = folds.build_record(splits.load_ids(folds.ROLE), seed=args.seed, parts=args.parts)
    args.out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record["folds"]))


if __name__ == "__main__":
    main()
