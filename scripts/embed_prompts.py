"""Embed every prompt of a prompt set with one model's text encoder.

Usage:
    uv run python scripts/embed_prompts.py --name ViT-L-14-quickgelu --pretrained openai \
        --prompts configs/prompts/v0.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

from dsm.embed.encoder import OpenClipEncoder
from dsm.embed.spec import ModelSpec
from dsm.label import textstore
from dsm.label.prompts import load_prompt_set


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--name", required=True)
    parser.add_argument("--pretrained", required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, default=Path("artifacts/text_embeddings"))
    args = parser.parse_args()

    prompt_set = load_prompt_set(args.prompts)
    # The resize mode only affects images; any value gives the same text encoder.
    spec = ModelSpec(name=args.name, pretrained=args.pretrained, resize_mode="squash")
    encoder = OpenClipEncoder(spec)
    path = textstore.text_store_path(args.out_root, spec.text_slug, prompt_set.version)
    n = textstore.write_text_store(path, prompt_set, spec.text_model_id, encoder.encode_texts)
    print(f"{n} prompts of set {prompt_set.version} -> {path}")


if __name__ == "__main__":
    main()
