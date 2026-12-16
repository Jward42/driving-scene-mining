"""Embed every sentence of a query set with the selected model's text encoder.

Usage:
    uv run python scripts/embed_queries.py --name ViT-L-14-quickgelu --pretrained openai \
        --queries configs/queries/q1.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

from dsm.embed.encoder import OpenClipEncoder
from dsm.embed.spec import ModelSpec
from dsm.retrieval import store
from dsm.retrieval.queries import load_query_set


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--name", required=True)
    parser.add_argument("--pretrained", required=True)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, default=Path("artifacts/text_embeddings"))
    args = parser.parse_args()

    query_set = load_query_set(args.queries)
    # The resize mode only affects images; any value gives the same text encoder.
    spec = ModelSpec(name=args.name, pretrained=args.pretrained, resize_mode="squash")
    encoder = OpenClipEncoder(spec)
    path = store.query_store_path(args.out_root, spec.text_slug, query_set.version)
    n = store.write_query_store(path, query_set, spec.text_model_id, encoder.encode_texts)
    print(f"{n} sentences of query set {query_set.version} -> {path}")


if __name__ == "__main__":
    main()
