"""Fit one confidence scale per label type on dev labels and measure the calibration.

Needs the embeddings of the dev role and of the training pool for the selected encoder
(scripts/embed_images.py) and the embeddings of the frozen prompts (scripts/embed_prompts.py).
The training pool is used as a second, larger set of labeled images: encoder and prompts
were ranked by their dev scores, and the scale is fitted on dev. Runs on a CPU. The test
role is not read.

Usage:
    uv run python scripts/calibrate.py
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import yaml

from dsm.calib import evaluate, figure, inputs, report
from dsm.embed.spec import ModelSpec
from dsm.label import textstore
from dsm.label.prompts import LABEL_TYPES, load_prompt_set

FIT_ROLE = "dev"
FIGURE_MIN_COUNT = 20  # bins with fewer images are drawn apart from the line
CHECK_ROLE = "probe_train"  # the test role is evaluated once, later, with everything frozen


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--encoder", type=Path, default=Path("configs/embed.yaml"))
    parser.add_argument("--labeling", type=Path, default=Path("configs/labeling.yaml"))
    parser.add_argument("--config", type=Path, default=Path("configs/calibration.yaml"))
    parser.add_argument("--prompts-dir", type=Path, default=Path("configs/prompts"))
    parser.add_argument("--embeddings-root", type=Path, default=Path("artifacts/embeddings"))
    parser.add_argument("--text-root", type=Path, default=Path("artifacts/text_embeddings"))
    parser.add_argument("--report", type=Path, default=Path("reports/calibration.md"))
    parser.add_argument("--metrics", type=Path, default=Path("reports/calibration.json"))
    parser.add_argument("--figure", type=Path, default=Path("reports/figures/calibration.png"))
    args = parser.parse_args(argv)

    spec = ModelSpec(**yaml.safe_load(args.encoder.read_text(encoding="utf-8"))["selected"])
    version = yaml.safe_load(args.labeling.read_text(encoding="utf-8"))["frozen_prompts"]
    raw = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if raw["native_scale"]["encoder"] != spec.text_model_id:
        raise SystemExit(
            f"{args.config} gives the native scale of {raw['native_scale']['encoder']}, but "
            f"the selected encoder is {spec.text_model_id}; look up that encoder's own scale"
        )
    settings = evaluate.Settings(
        native_scale=float(raw["native_scale"]["value"]),
        low=float(raw["search"]["low"]),
        high=float(raw["search"]["high"]),
        bins=raw["bins"],
        folds=raw["folds"],
        seed=raw["seed"],
        resamples=raw["bootstrap"]["resamples"],
        level=float(raw["bootstrap"]["level"]),
    )
    prompt_set = load_prompt_set(args.prompts_dir / f"{version}.yaml")
    text_path = textstore.text_store_path(args.text_root, spec.text_slug, version)
    fit = inputs.load_role(FIT_ROLE, spec, args.embeddings_root, prompt_set, text_path)
    check = inputs.load_role(CHECK_ROLE, spec, args.embeddings_root, prompt_set, text_path)

    results = {
        t: evaluate.calibrate(
            fit[t].scores,
            fit[t].y,
            fit[t].classes,
            settings,
            held_out=(check[t].scores, check[t].y),
        )
        for t in LABEL_TYPES
    }

    figure.reliability_figure(
        {
            t: {
                report.NAMES[evaluate.NATIVE]: r.fit.variants[evaluate.NATIVE].bins,
                report.NAMES[evaluate.CROSS_FITTED]: r.fit.variants[evaluate.CROSS_FITTED].bins,
            }
            for t, r in results.items()
        },
        args.figure,
        title=f"Zero-shot label confidence on the {FIT_ROLE} role, before and after fitting",
        min_count=FIGURE_MIN_COUNT,
    )
    for path in (args.report, args.metrics):
        path.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        report.render(
            results,
            settings,
            model_id=spec.model_id,
            prompt_version=version,
            fit_role=FIT_ROLE,
            check_role=CHECK_ROLE,
            figure=Path(os.path.relpath(args.figure, args.report.parent)).as_posix(),
            figure_min_count=FIGURE_MIN_COUNT,
            notes=raw.get("notes", []),
        ),
        encoding="utf-8",
    )
    args.metrics.write_text(
        json.dumps(
            report.summarise(results, settings, model_id=spec.model_id, prompt_version=version),
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    fitted = ", ".join(f"{t} {r.scale:.2f}" for t, r in results.items())
    print(f"fitted scales: {fitted} -> {args.report}, {args.metrics}, {args.figure}")


if __name__ == "__main__":
    main()
