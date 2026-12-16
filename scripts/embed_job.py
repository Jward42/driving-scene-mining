"""Run the whole embedding job: unpack the image archive, embed the given roles.

Meant to be the one command a batch machine runs. It can be started again after any
interruption and continues where the stores on disk end; every start appends to
``<out-root>/job.jsonl``.

Usage:
    python scripts/embed_job.py --roles dev probe_train test --workers 8
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import yaml

from dsm import runinfo
from dsm.data import splits
from dsm.data.archives import ArchiveSpec, unpack_one
from dsm.embed import job, store
from dsm.embed.spec import EmbedConfig, ModelSpec

IMAGES = "bdd100k/images"
EMBED_SCRIPT = Path(__file__).with_name("embed_images.py")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--roles", nargs="+", required=True, choices=splits.ROLES)
    parser.add_argument("--encoder", type=Path, default=Path("configs/embed.yaml"))
    parser.add_argument("--root", type=Path, default=Path("data/raw"))
    parser.add_argument("--sources", type=Path, default=Path("data_sources.json"))
    parser.add_argument("--out-root", type=Path, default=Path("artifacts/embeddings"))
    parser.add_argument("--precision", default="fp16", choices=["fp16", "fp32"])
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--shard-size", type=int, default=5000)
    parser.add_argument("--limit", type=int, help="only the first N ids of each role (for trials)")
    args = parser.parse_args()

    selected = yaml.safe_load(args.encoder.read_text(encoding="utf-8"))["selected"]
    config = EmbedConfig(
        encoder=ModelSpec(**selected),
        precision=args.precision,
        batch_size=args.batch_size,
        workers=args.workers,
        shard_size=args.shard_size,
    )
    entry = next(
        e
        for e in json.loads(args.sources.read_text(encoding="utf-8"))["archives"]
        if e["unpack_to"] == IMAGES
    )
    archive = ArchiveSpec(entry["archive"], entry["unpack_to"], entry["sha256"])
    passthrough = [
        "--images-root",
        str(args.root / IMAGES / "100k"),
        "--unpacked-root",
        str(args.root / IMAGES),
        "--out-root",
        str(args.out_root),
        *([] if args.limit is None else ["--limit", str(args.limit)]),
    ]

    def unpack() -> Mapping[str, Any]:
        return {"outcome": unpack_one(archive, args.root)}

    def embed(role: str) -> Callable[[], Mapping[str, Any]]:
        def step() -> Mapping[str, Any]:
            command = job.embed_command(sys.executable, EMBED_SCRIPT, config, role, passthrough)
            subprocess.run(command, check=True)
            subset = role if args.limit is None else f"{role}-first{args.limit}"
            store_dir = args.out_root / config.encoder.slug / subset
            if not store.is_complete(store_dir):
                raise RuntimeError(f"{store_dir} is not complete after its extraction returned")
            last = json.loads(
                (store_dir / "runs.jsonl").read_text(encoding="utf-8").splitlines()[-1]
            )
            return {"role": role, "store": store_dir.as_posix(), "stats": last.get("stats")}

        return step

    steps = [("unpack", unpack), *[(f"embed {role}", embed(role)) for role in args.roles]]
    header = {
        "run": runinfo.collect(),
        "config": config.model_dump() | {"roles": args.roles, "limit": args.limit},
    }
    seconds = job.run_job(steps, args.out_root / job.RECORD_NAME, header)
    print(f"job finished in {seconds:.0f} s: {', '.join(args.roles)}")


if __name__ == "__main__":
    main()
