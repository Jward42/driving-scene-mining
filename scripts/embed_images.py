"""Compute image embeddings for one data role with one pretrained model.

The store is written to ``<out-root>/<model slug>/<role>/`` and can be resumed: run the same
command again after an interruption and only the missing shards are computed.

Embedding images of the test role is allowed: only its labels are locked.

Usage:
    uv run python scripts/embed_images.py --name ViT-L-14-quickgelu --pretrained openai \
        --resize-mode shortest --role dev
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import get_args

from tqdm import tqdm

from dsm import runinfo, tracking
from dsm.data import splits
from dsm.embed.encoder import OpenClipEncoder
from dsm.embed.extract import ExtractStats, extract
from dsm.embed.source import describe_source
from dsm.embed.spec import EmbedConfig, ModelSpec, ResizeMode


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--name", required=True, help="open_clip architecture")
    parser.add_argument("--pretrained", required=True, help="open_clip pretrained tag")
    parser.add_argument("--resize-mode", required=True, choices=get_args(ResizeMode))
    parser.add_argument("--role", required=True, choices=splits.ROLES)
    parser.add_argument("--images-root", type=Path, default=Path("data/raw/bdd100k/images/100k"))
    parser.add_argument(
        "--unpacked-root",
        type=Path,
        default=Path("data/raw/bdd100k/images"),
        help="directory the image archive was unpacked into (holds the extraction marker)",
    )
    parser.add_argument("--out-root", type=Path, default=Path("artifacts/embeddings"))
    parser.add_argument("--precision", default="fp16", choices=["fp16", "fp32"])
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--shard-size", type=int, default=5000)
    parser.add_argument("--limit", type=int, help="only the first N ids of the role (for trials)")
    args = parser.parse_args()

    config = EmbedConfig(
        encoder=ModelSpec(name=args.name, pretrained=args.pretrained, resize_mode=args.resize_mode),
        precision=args.precision,
        batch_size=args.batch_size,
        workers=args.workers,
        shard_size=args.shard_size,
    )
    spec = config.encoder
    ids = splits.load_ids(args.role)
    subset = args.role if args.limit is None else f"{args.role}-first{args.limit}"
    if args.limit is not None:
        ids = ids[: args.limit]
    official = splits.ROLE_TO_OFFICIAL[args.role]
    images_dir = args.images_root / official
    paths = {image_id: images_dir / f"{image_id}.jpg" for image_id in ids}
    store_dir = args.out_root / spec.slug / subset

    # Which pixels went in is part of what a store is: the archive the images came from
    # (after checking the directory still matches what was unpacked), where in it they
    # were read, the transform, and the libraries that decode and resample.
    source = describe_source(images_dir, args.unpacked_root)
    encoder = OpenClipEncoder(spec, precision=config.precision)
    info = runinfo.collect()
    settings = config.model_dump() | {"role": args.role, "limit": args.limit}
    libraries = ("torch", "torchvision", "open-clip-torch", "pillow")
    produced_with = {
        "precision": config.precision,
        **{name: str(info["packages"][name]) for name in libraries},
        "preprocess": encoder.preprocess_description,
        **source,
    }
    header = {"run": info, "config": settings, "model_id": spec.model_id, "dim": encoder.dim}

    def log_line(record: dict[str, object]) -> None:
        with open(store_dir / "runs.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")

    def log_finish(stats: ExtractStats) -> None:
        rate = stats.images_per_second
        log_line(
            {
                "event": "end",
                **header,
                "stats": {
                    "n_images": stats.n_images,
                    "images_encoded": stats.images_encoded,
                    "shards_written": stats.shards_written,
                    "shards_skipped": stats.shards_skipped,
                    "seconds": round(stats.seconds, 3),
                    "images_per_second": None if rate is None else round(rate, 1),
                },
            }
        )

    with (
        tracking.run("embed", f"{spec.slug}/{subset}", settings) as mlflow,
        tqdm(total=0, unit="shard", desc=f"{spec.slug}/{subset}") as bar,
    ):

        def on_shard(done: int, total: int) -> None:
            bar.total = total
            bar.update(done - bar.n)

        # Both log lines are written while this process holds the store's writer lock: the
        # first once the store has accepted this run, so a run that is killed still leaves
        # a record of its environment; the second after the completion record.
        stats = extract(
            encoder,
            spec.model_id,
            paths,
            store_dir,
            batch_size=config.batch_size,
            workers=config.workers,
            shard_size=config.shard_size,
            on_shard=on_shard,
            produced_with=produced_with,
            on_start=lambda: log_line({"event": "start", **header}),
            on_finish=log_finish,
        )
        mlflow.set_tags({"git_commit": info["git_commit"], "git_dirty": info["git_dirty"]})
        mlflow.log_metrics(
            {
                "images_encoded": stats.images_encoded,
                "seconds": stats.seconds,
                "shards_written": stats.shards_written,
                "shards_skipped": stats.shards_skipped,
            }
        )
        if stats.images_per_second is not None:
            mlflow.log_metric("images_per_second", stats.images_per_second)

    rate = "n/a" if stats.images_per_second is None else f"{stats.images_per_second:.0f}"
    print(
        f"{spec.model_id} {subset}: {stats.n_images:,} images, dim {encoder.dim}, "
        f"{stats.shards_written} shards written, {stats.shards_skipped} skipped, "
        f"{stats.seconds:.1f} s, {rate} images/s end to end -> {store_dir}"
    )


if __name__ == "__main__":
    main()
