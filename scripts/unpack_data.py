"""Verify the downloaded archives against recorded checksums and unpack them.

Each archive goes into its own directory under ``data/raw/``. A directory that was already
produced from the same archive is left alone; one produced from a different archive is an
error.

Usage:
    uv run python scripts/unpack_data.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dsm.data.archives import ArchiveSpec, unpack_one


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", type=Path, default=Path("data/raw"))
    parser.add_argument("--sources", type=Path, default=Path("data_sources.json"))
    parser.add_argument("--only", help="unpack only the entry with this unpack_to value")
    args = parser.parse_args()

    sources = json.loads(args.sources.read_text(encoding="utf-8"))
    entries = [e for e in sources["archives"] if args.only in (None, e["unpack_to"])]
    if not entries:
        raise SystemExit(f"no archive in {args.sources} unpacks to {args.only!r}")
    for entry in entries:
        spec = ArchiveSpec(entry["archive"], entry["unpack_to"], entry["sha256"])
        print(f"{unpack_one(spec, args.root):10s} {spec.archive} -> {args.root / spec.unpack_to}")


if __name__ == "__main__":
    main()
