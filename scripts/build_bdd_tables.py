"""Build the BDD100K ground-truth tables, the role assignment, and the label report.

Parses every label file, checks the tables against their contracts, assigns each image to a
role, verifies the assignment against the committed manifest, and writes one ground-truth
file per role. This is the only program that reads raw test-role labels; what it publishes
about them is limited to one aggregate per attribute (see ``dsm.data.bdd_report``). Its
console output follows the same rule: box counts are printed for the open roles only.

Usage:
    uv run python scripts/build_bdd_tables.py                   # verify against the manifest
    uv run python scripts/build_bdd_tables.py --write-manifest  # first run only
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc

from dsm import contracts
from dsm.data import bdd_report, splits
from dsm.data.bdd import OPEN_OFFICIAL_SPLITS, build_store_tables


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--labels-root", type=Path, default=Path("data/raw/bdd100k/labels/100k"))
    parser.add_argument("--out-dir", type=Path, default=splits.DEFAULT_ARTIFACT_DIR)
    parser.add_argument("--manifest", type=Path, default=splits.DEFAULT_MANIFEST_PATH)
    parser.add_argument(
        "--report", type=Path, default=Path("reports/bdd100k_label_distribution.md")
    )
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--write-manifest", action="store_true", help="first run only")
    args = parser.parse_args()

    start = time.perf_counter()
    # The one place that parses held-out label files: it builds the store they are locked in.
    images, objects = build_store_tables(args.labels_root, workers=args.workers)
    parse_seconds = time.perf_counter() - start

    contracts.validate(images, contracts.BDD_IMAGE_LABELS_CONTRACT)
    contracts.validate(objects, contracts.BDD_OBJECTS_CONTRACT)
    contracts.check_box_counts_match(images, objects)

    roles = splits.assign_roles(images)
    if args.write_manifest:
        if args.manifest.exists():
            raise SystemExit(f"{args.manifest} exists; the split is fixed. Refusing to overwrite.")
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest = splits.build_manifest(roles)
        args.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    else:
        splits.verify_manifest(roles, args.manifest)

    splits.write_role_tables(images, objects, roles, args.out_dir)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(bdd_report.render(images, roles), encoding="utf-8")

    open_boxes = objects.filter(
        pc.is_in(objects["split_official"], pa.array(OPEN_OFFICIAL_SPLITS))
    ).num_rows
    print(f"images={images.num_rows:,} open_role_boxes={open_boxes:,} parse_s={parse_seconds:.1f}")
    for role, info in splits.build_manifest(roles).items():
        print(f"{role:12s} {info['count']:>7,}  sha256={str(info['sha256'])[:16]}")
    print(f"wrote {args.out_dir}/ and {args.report}")


if __name__ == "__main__":
    main()
