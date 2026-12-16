"""Measure how much half precision changes the embeddings of real images.

Embeds the same images once in half precision (as the pipeline does) and once in full
precision, and reports the cosine similarity between the two results image by image.

Usage:
    uv run python scripts/compare_precision.py --name ViT-L-14-quickgelu --pretrained openai \
        --resize-mode shortest
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import get_args

import numpy as np
import torch
from PIL import Image

from dsm.data import splits
from dsm.embed.encoder import OpenClipEncoder
from dsm.embed.spec import ModelSpec, ResizeMode
from dsm.reporting import md_table


def embed(encoder: OpenClipEncoder, paths: list[Path], batch_size: int) -> np.ndarray:
    rows = []
    for start in range(0, len(paths), batch_size):
        images = []
        for path in paths[start : start + batch_size]:
            with Image.open(path) as image:
                images.append(encoder.preprocess(image.convert("RGB")))
        rows.append(encoder.encode_images(torch.stack(images)))
    return np.concatenate(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--name", required=True)
    parser.add_argument("--pretrained", required=True)
    parser.add_argument("--resize-mode", required=True, choices=get_args(ResizeMode))
    parser.add_argument("--images", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--images-root", type=Path, default=Path("data/raw/bdd100k/images/100k"))
    parser.add_argument("--report", type=Path, default=Path("reports/precision_check.md"))
    args = parser.parse_args()

    spec = ModelSpec(name=args.name, pretrained=args.pretrained, resize_mode=args.resize_mode)
    ids = splits.load_ids("dev")[: args.images]
    paths = [args.images_root / splits.ROLE_TO_OFFICIAL["dev"] / f"{i}.jpg" for i in ids]
    half = embed(OpenClipEncoder(spec, precision="fp16"), paths, args.batch_size)
    full = embed(OpenClipEncoder(spec, precision="fp32"), paths, args.batch_size)
    cosine = (half.astype(np.float64) * full.astype(np.float64)).sum(axis=1)
    order = np.argsort(cosine)

    lines = [
        "# Half precision against full precision",
        "",
        f"Model `{spec.model_id}`. The first {len(ids):,} images of the `dev` role (in id order) "
        "were embedded twice on the same GPU, once with half-precision autocast and once in "
        "full precision. Cosine similarity is between the two embeddings of the same image; "
        "1 means identical direction. One run.",
        "",
        md_table(
            ["images", "min", "1st percentile", "median", "mean", "max"],
            [
                (
                    len(ids),
                    float(cosine.min()),
                    float(np.percentile(cosine, 1)),
                    float(np.median(cosine)),
                    float(cosine.mean()),
                    float(cosine.max()),
                )
            ],
            float_digits=6,
        ),
        "",
        "The five images that differ most:",
        "",
        md_table(
            ["image_id", "cosine"], [(ids[i], float(cosine[i])) for i in order[:5]], float_digits=6
        ),
        "",
    ]
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text("\n".join(lines), encoding="utf-8")
    print(f"min {cosine.min():.6f} median {np.median(cosine):.6f} -> {args.report}")


if __name__ == "__main__":
    main()
