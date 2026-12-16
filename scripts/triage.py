"""Choose confidence thresholds for accepting zero-shot labels and report what they deliver.

Thresholds are chosen on the labels of one open role and applied unchanged to the other;
the config names the two (dev and the training pool unless it says otherwise). Needs the
embeddings of both roles for the selected encoder, the embeddings of the frozen prompts, and
the scales fitted by scripts/calibrate.py. Runs on a CPU. The test role is not read.

Usage:
    uv run python scripts/triage.py
    uv run python scripts/triage.py --config configs/triage_pool.yaml \\
        --report reports/triage_pool.md --metrics reports/triage_pool.json \\
        --figure reports/figures/triage_pool.png
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import yaml

from dsm.calib import inputs, temperature
from dsm.data import splits, training
from dsm.embed.spec import ModelSpec
from dsm.label import textstore
from dsm.label.prompts import LABEL_TYPES, load_prompt_set
from dsm.label.zeroshot import predict
from dsm.triage import evaluate, figure, report

FIT_ROLE = "dev"
CHECK_ROLE = "probe_train"  # the test role is evaluated once, later, with everything frozen
TUNED_ROLE = "dev"  # encoder, prompts and scale were chosen on these labels
FIGURE_MIN_ACCEPTED = 50  # the curves start where this many labels are accepted
MARKED_RULE = "per_class_guarded"


def labels(scored: inputs.Scored, scale: float) -> evaluate.Labels:
    """The automatic labels of one role with their confidence under the fitted scale."""
    predicted = predict(scored.scores)
    probs = np.exp(temperature.log_probabilities(scored.scores, scale))
    return evaluate.Labels(
        confidence=probs[np.arange(len(predicted)), predicted],
        predicted=predicted,
        correct=predicted == scored.y,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--encoder", type=Path, default=Path("configs/embed.yaml"))
    parser.add_argument("--labeling", type=Path, default=Path("configs/labeling.yaml"))
    parser.add_argument("--config", type=Path, default=Path("configs/triage.yaml"))
    parser.add_argument("--calibration", type=Path, default=Path("reports/calibration.json"))
    parser.add_argument("--prompts-dir", type=Path, default=Path("configs/prompts"))
    parser.add_argument("--embeddings-root", type=Path, default=Path("artifacts/embeddings"))
    parser.add_argument("--text-root", type=Path, default=Path("artifacts/text_embeddings"))
    parser.add_argument("--report", type=Path, default=Path("reports/triage.md"))
    parser.add_argument("--metrics", type=Path, default=Path("reports/triage.json"))
    parser.add_argument("--figure", type=Path, default=Path("reports/figures/triage.png"))
    args = parser.parse_args(argv)

    spec = ModelSpec(**yaml.safe_load(args.encoder.read_text(encoding="utf-8"))["selected"])
    version = yaml.safe_load(args.labeling.read_text(encoding="utf-8"))["frozen_prompts"]
    raw = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    settings = evaluate.Settings(
        targets=tuple(float(t) for t in raw["targets"]),
        guard_level=float(raw["guard_level"]),
        interval_level=float(raw["interval_level"]),
    )
    fit_role, check_role = raw.get("fit_role", FIT_ROLE), raw.get("check_role", CHECK_ROLE)
    if fit_role == check_role or not {fit_role, check_role} <= set(splits.OPEN_ROLES):
        raise SystemExit(
            f"{args.config}: thresholds are chosen on one open role and checked on another, "
            f"not on {fit_role!r} and {check_role!r}"
        )
    calibration = json.loads(args.calibration.read_text(encoding="utf-8"))
    # Scales fitted for the scores of another encoder or prompt set would give confidences
    # that mean something else, without any error.
    fitted_for = (calibration.get("encoder"), calibration.get("prompts"))
    if fitted_for != (spec.model_id, version):
        raise SystemExit(
            f"{args.calibration} holds scales fitted for {fitted_for}, "
            f"not for {(spec.model_id, version)}; run the calibration again"
        )
    scales = {t: float(calibration[t]["scale"]) for t in LABEL_TYPES}
    native_scale = float(calibration["settings"]["native_scale"])
    prompt_set = load_prompt_set(args.prompts_dir / f"{version}.yaml")
    text_path = textstore.text_store_path(args.text_root, spec.text_slug, version)
    fit = inputs.load_role(fit_role, spec, args.embeddings_root, prompt_set, text_path)
    check = inputs.load_role(check_role, spec, args.embeddings_root, prompt_set, text_path)

    masks = {
        t: np.array([training.eligible(i) for i in fit[t].image_ids], dtype=bool)
        if fit_role == "probe_train"
        else None
        for t in LABEL_TYPES
    }
    results = {
        t: evaluate.run(
            labels(fit[t], scales[t]),
            tuple(fit[t].classes),
            settings,
            check=labels(check[t], scales[t]),
            fit_mask=masks[t],
        )
        for t in LABEL_TYPES
    }

    scale_effects = {
        t: evaluate.compare_scales(
            results[t],
            labels(check[t], scales[t]),
            labels(fit[t], native_scale),
            labels(check[t], native_scale),
            settings,
            fit_mask=masks[t],
        )
        for t in LABEL_TYPES
    }

    panels = {}
    for t, triage in results.items():
        assert triage.check_curve is not None
        points = []
        for target in settings.targets:
            on_check = triage.results[(target, MARKED_RULE)].check
            assert on_check is not None
            if on_check.accepted:
                points.append((on_check.coverage, on_check.accuracy))
        panels[t] = figure.Panel(
            curves={
                f"one threshold, {fit_role}": triage.fit_curve,
                f"one threshold, {check_role}": triage.check_curve,
            },
            points=points,
            points_name=f"{report.RULE_NAMES[MARKED_RULE]}, {check_role}",
        )
    figure.triage_figure(
        panels,
        args.figure,
        title="Accuracy of accepted zero-shot labels against the share accepted",
        targets=settings.targets,
        min_accepted=FIGURE_MIN_ACCEPTED,
    )
    for path in (args.report, args.metrics):
        path.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        report.render(
            results,
            settings,
            model_id=spec.model_id,
            prompt_version=version,
            scales=scales,
            fit_role=fit_role,
            check_role=check_role,
            tuned_role=TUNED_ROLE,
            n_undefined={t: (fit[t].n_undefined, check[t].n_undefined) for t in LABEL_TYPES},
            native_scale=native_scale,
            scale_effects=scale_effects,
            figure=Path(os.path.relpath(args.figure, args.report.parent)).as_posix(),
            figure_min_accepted=FIGURE_MIN_ACCEPTED,
            notes=raw.get("notes", []),
        ),
        encoding="utf-8",
    )
    args.metrics.write_text(
        json.dumps(
            report.summarise(
                results,
                settings,
                scales,
                model_id=spec.model_id,
                prompt_version=version,
                native_scale=native_scale,
                scale_effects=scale_effects,
                fit_role=fit_role,
                check_role=check_role,
            ),
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"{len(results)} label types, {len(settings.targets)} targets -> {args.report}")


if __name__ == "__main__":
    main()
