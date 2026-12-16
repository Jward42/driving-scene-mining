"""Score every prompt set of configs/labeling.yaml on the dev role.

Needs the dev embeddings of the encoder pinned in that file (scripts/embed_images.py) and
the prompt embeddings of every listed version (scripts/embed_prompts.py). Runs on a CPU.

Usage:
    uv run python scripts/tune_prompts.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from dsm.data import splits
from dsm.embed.spec import ModelSpec
from dsm.label import selection, textstore, tuning
from dsm.label.prompts import LABEL_TYPES, load_prompt_set

ROLE = "dev"  # prompts are a tuned setting: they may only look at dev labels
#: First line of every per-version report; only files that start with it are ever removed.
GENERATED_MARK = "# Prompt set `"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--labeling", type=Path, default=Path("configs/labeling.yaml"))
    parser.add_argument("--prompts-dir", type=Path, default=Path("configs/prompts"))
    parser.add_argument("--embeddings-root", type=Path, default=Path("artifacts/embeddings"))
    parser.add_argument("--text-root", type=Path, default=Path("artifacts/text_embeddings"))
    parser.add_argument("--report", type=Path, default=Path("reports/prompt_tuning.md"))
    parser.add_argument("--details-dir", type=Path, default=Path("reports/prompts"))
    parser.add_argument("--metrics", type=Path, default=Path("reports/prompt_tuning.json"))
    args = parser.parse_args(argv)

    config = yaml.safe_load(args.labeling.read_text(encoding="utf-8"))
    spec = ModelSpec(**config["tuned_on"])
    listed = config["prompt_versions"]
    labels = splits.load_labels("image_labels", ROLE)
    reference = splits.load_labels("image_labels", "probe_train")
    ids = labels["image_id"].to_pylist()
    truth = {t: dict(zip(ids, labels[t].to_pylist(), strict=True)) for t in LABEL_TYPES}
    reference_truth = {t: reference[t].to_pylist() for t in LABEL_TYPES}

    versions = []
    for name in listed:
        prompt_set = load_prompt_set(args.prompts_dir / f"{name}.yaml")
        result = selection.evaluate_candidate(
            spec,
            args.embeddings_root / spec.slug / ROLE,
            textstore.text_store_path(args.text_root, spec.text_slug, name),
            prompt_set,
            truth,
            reference_truth,
        )
        versions.append(tuning.VersionResult(prompt_set, result))
        print(f"{name:6s} mean macro F1 {100 * result.mean_macro_f1:.2f}")

    # Checked before anything is written: a freeze that is not what the rule picks must not
    # end up next to a report that names another set.
    frozen = config.get("frozen_prompts")
    picked = tuning.leader(versions).version
    if frozen is not None and frozen != picked:
        raise SystemExit(
            f"{args.labeling} freezes {frozen!r}, but the rule picks {picked!r} on "
            f"{spec.model_id}; nothing was written"
        )

    for path in (args.report, args.metrics):
        path.parent.mkdir(parents=True, exist_ok=True)
    args.details_dir.mkdir(parents=True, exist_ok=True)
    # Reports of versions that were taken off the list are removed; any other file in the
    # directory is left alone.
    for stale in args.details_dir.glob("*.md"):
        if stale.stem not in listed and stale.read_text(encoding="utf-8").startswith(
            GENERATED_MARK
        ):
            stale.unlink()
    for version in versions:
        (args.details_dir / f"{version.version}.md").write_text(
            tuning.render_version(version, spec, ROLE), encoding="utf-8"
        )
    args.report.write_text(tuning.render_summary(versions, spec, ROLE), encoding="utf-8")
    args.metrics.write_text(
        json.dumps(tuning.metrics_payload(versions), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {args.report}, {args.metrics} and {len(versions)} files in {args.details_dir}")


if __name__ == "__main__":
    main()
