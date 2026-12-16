"""Download the weights of the selected encoder into the model cache.

Run while a container image is built, so that a run of the image finds the weights on
disk and needs no network. The encoder is built on the CPU exactly as a run builds it, so
what is fetched is what a run asks for, and the checks a run makes are made here too.

Usage:
    python scripts/fetch_weights.py --encoder configs/embed.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from dsm.embed.encoder import OpenClipEncoder
from dsm.embed.spec import ModelSpec


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--encoder", type=Path, default=Path("configs/embed.yaml"))
    args = parser.parse_args()
    spec = ModelSpec(**yaml.safe_load(args.encoder.read_text(encoding="utf-8"))["selected"])
    encoder = OpenClipEncoder(spec, device="cpu", precision="fp32")
    print(f"{spec.model_id}: weights in the cache, embedding size {encoder.dim}")


if __name__ == "__main__":
    main()
