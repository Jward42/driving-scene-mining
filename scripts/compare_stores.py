"""Compare the embeddings two machines made of the same images.

Both machines ran the same job on the same images; this reads the two sets of stores role
by role and reports, image by image, how far the embeddings differ. For the ``dev`` role it
also labels the images from both and counts the labels that changed. The other roles are
compared as vectors only: no ground truth of theirs is read.

Usage:
    uv run python scripts/compare_stores.py --other /path/to/downloaded/embeddings \
        --other-name "the rented machine" --report reports/cloud_embeddings
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from dsm.bench.quality import compare_labels, cosine_stats
from dsm.data import splits
from dsm.embed import store
from dsm.embed.spec import ModelSpec
from dsm.label import textstore
from dsm.label.prompts import LABEL_TYPES, load_prompt_set
from dsm.reporting import md_table

ROLES = ("dev", "probe_train", "test")
LABELLED_ROLE = "dev"


def compare_role(reference_dir: Path, other_dir: Path, model_id: str) -> dict[str, Any]:
    ids, reference = store.load(reference_dir, model_id=model_id)
    other_ids, other = store.load(other_dir, model_id=model_id)
    if ids != other_ids:
        raise SystemExit(f"{other_dir} holds other images than {reference_dir}")
    stats = cosine_stats(other, reference)
    return {
        "images": stats.n,
        "identical_rows": int((reference == other).all(axis=1).sum()),
        "largest_difference_in_one_number": float(np.abs(reference - other).max()),
        "cosine": {
            "min": stats.minimum,
            "first_percentile": stats.first_percentile,
            "median": stats.median,
        },
        "same_shard_files": sorted(
            name
            for name, digest in json.loads((reference_dir / store.COMPLETE_NAME).read_text())[
                "shards"
            ].items()
            if json.loads((other_dir / store.COMPLETE_NAME).read_text())["shards"].get(name)
            == digest
        ),
        "shard_files": int(store.read_meta(reference_dir)["n_shards"]),
    }


def dev_labels(args: argparse.Namespace, spec: ModelSpec) -> dict[str, Any]:
    version = yaml.safe_load(args.labeling.read_text(encoding="utf-8"))["frozen_prompts"]
    prompt_set = load_prompt_set(args.prompts_dir / f"{version}.yaml")
    text_path = textstore.text_store_path(args.text_root, spec.text_slug, version)
    labels = splits.load_labels("image_labels", LABELLED_ROLE)
    ids = labels["image_id"].to_pylist()
    reference = store.load(args.reference / spec.slug / LABELLED_ROLE, ids, model_id=spec.model_id)
    other = store.load(args.other / spec.slug / LABELLED_ROLE, ids, model_id=spec.model_id)
    result: dict[str, Any] = {"prompts": version}
    for label_type in LABEL_TYPES:
        classes, matrix = textstore.read_class_matrix(
            text_path, prompt_set, label_type, spec.text_model_id
        )
        comparison = compare_labels(
            label_type, classes, matrix, labels[label_type].to_pylist(), other[1], reference[1]
        )
        result[label_type] = {
            "scored": comparison.n_scored,
            "changed": comparison.changed,
            "changed_to_right": comparison.changed_to_right,
            "changed_to_wrong": comparison.changed_to_wrong,
            "accuracy": comparison.accuracy,
            "reference_accuracy": comparison.reference_accuracy,
        }
    return result


def render(record: dict[str, Any]) -> str:
    other = record["other_name"]
    lines = [
        f"# The embeddings of {other} against this machine's",
        "",
        f"Encoder `{record['model_id']}`. Both machines embedded the same images with the same "
        "code and weights. Cosine similarity is between the two embeddings of one image; 1 "
        "means the same direction. Each store was read once.",
        "",
        md_table(
            [
                "role",
                "images",
                "rows equal in every number",
                "store files equal byte for byte",
                "cosine min",
                "cosine 1st percentile",
                "cosine median",
                "largest difference in one number",
            ],
            [
                (
                    role,
                    r["images"],
                    r["identical_rows"],
                    f"{len(r['same_shard_files'])} of {r['shard_files']}",
                    r["cosine"]["min"],
                    r["cosine"]["first_percentile"],
                    r["cosine"]["median"],
                    r["largest_difference_in_one_number"],
                )
                for role, r in record["roles"].items()
            ],
            float_digits=6,
        ),
        "",
        f"## Labels of the `{LABELLED_ROLE}` role",
        "",
        f"The frozen prompts (`{record['dev_labels']['prompts']}`) label every image of the "
        f"`{LABELLED_ROLE}` role from both sets of embeddings. An image counts as changed when "
        "the two labels differ. Images without a defined ground truth are left out. No other "
        "role was labelled for this comparison.",
        "",
        md_table(
            [
                "label type",
                "images scored",
                "labels changed",
                "changed to right",
                "changed to wrong",
                "accuracy here",
                f"accuracy from {other}",
            ],
            [
                (
                    t,
                    v["scored"],
                    v["changed"],
                    v["changed_to_right"],
                    v["changed_to_wrong"],
                    v["reference_accuracy"],
                    v["accuracy"],
                )
                for t, v in record["dev_labels"].items()
                if t != "prompts"
            ],
            float_digits=4,
        ),
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--reference", type=Path, default=Path("artifacts/embeddings"))
    parser.add_argument("--other", type=Path, required=True)
    parser.add_argument("--other-name", default="the other machine")
    parser.add_argument("--encoder", type=Path, default=Path("configs/embed.yaml"))
    parser.add_argument("--labeling", type=Path, default=Path("configs/labeling.yaml"))
    parser.add_argument("--prompts-dir", type=Path, default=Path("configs/prompts"))
    parser.add_argument("--text-root", type=Path, default=Path("artifacts/text_embeddings"))
    parser.add_argument("--report", type=Path, default=Path("reports/cloud_embeddings"))
    args = parser.parse_args()

    spec = ModelSpec(**yaml.safe_load(args.encoder.read_text(encoding="utf-8"))["selected"])
    record = {
        "model_id": spec.model_id,
        "other_name": args.other_name,
        "roles": {
            role: compare_role(
                args.reference / spec.slug / role, args.other / spec.slug / role, spec.model_id
            )
            for role in ROLES
        },
        "dev_labels": dev_labels(args, spec),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.with_suffix(".json").write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    args.report.with_suffix(".md").write_text(render(record), encoding="utf-8")
    for role, r in record["roles"].items():
        print(f"{role}: {r['images']:,} images, cosine min {r['cosine']['min']:.6f}")


if __name__ == "__main__":
    main()
