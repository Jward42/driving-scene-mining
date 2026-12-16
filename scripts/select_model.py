"""Compare the candidate models of configs/embed.yaml on the dev role.

Needs the dev embeddings (scripts/embed_images.py) and the prompt embeddings
(scripts/embed_prompts.py) of every candidate. Runs on a CPU.

Usage:
    uv run python scripts/select_model.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from dsm.data import splits
from dsm.embed.spec import ModelSpec
from dsm.label import selection, textstore
from dsm.label.prompts import LABEL_TYPES, load_prompt_set

ROLE = "dev"  # model choice is a tuned decision: it may only look at dev labels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--candidates", type=Path, default=Path("configs/embed.yaml"))
    parser.add_argument("--prompts", type=Path, default=Path("configs/prompts/v0.yaml"))
    parser.add_argument("--embeddings-root", type=Path, default=Path("artifacts/embeddings"))
    parser.add_argument("--text-root", type=Path, default=Path("artifacts/text_embeddings"))
    parser.add_argument("--report", type=Path, default=Path("reports/model_selection.md"))
    args = parser.parse_args()

    config = yaml.safe_load(args.candidates.read_text(encoding="utf-8"))
    prompt_set = load_prompt_set(args.prompts)
    labels = splits.load_labels("image_labels", ROLE)
    reference = splits.load_labels("image_labels", "probe_train")
    ids = labels["image_id"].to_pylist()
    truth = {t: dict(zip(ids, labels[t].to_pylist(), strict=True)) for t in LABEL_TYPES}
    reference_truth = {t: reference[t].to_pylist() for t in LABEL_TYPES}

    results = []
    for candidate in config["candidates"]:
        for resize_mode in config["resize_modes"]:
            spec = ModelSpec(resize_mode=resize_mode, **candidate)
            result = selection.evaluate_candidate(
                spec,
                args.embeddings_root / spec.slug / ROLE,
                textstore.text_store_path(args.text_root, spec.text_slug, prompt_set.version),
                prompt_set,
                truth,
                reference_truth,
            )
            results.append(result)
            print(f"{spec.model_id:55s} mean macro F1 {100 * result.mean_macro_f1:.2f}")

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(selection.render(results, prompt_set, ROLE), encoding="utf-8")
    print(f"wrote {args.report}")


if __name__ == "__main__":
    main()
